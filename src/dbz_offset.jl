using NCDatasets
using Dates

# Default NOAA P-3 reflectivity correction.
const P3_DBZ_INNER_KM = 5.6

const DEFAULT_P3_DBZ_OFFSETS = Dict(
    "N42" => 9.0,
    "N43" => 5.0,
)

"""
    infer_p3_aircraft(source::AbstractString)

Infer the NOAA P-3 aircraft identifier from a filename, path,
or aircraft identifier.

Recognized N42 forms include N42, NOAA42, 2TM, and 2TS.
Recognized N43 forms include N43, NOAA43, 3TM, and 3TS.
"""
function infer_p3_aircraft(source::AbstractString)
    s = uppercase(source)

    if occursin("N42", s) ||
       occursin("NOAA42", s) ||
       occursin("2TM", s) ||
       occursin("2TS", s)

        return "N42"

    elseif occursin("N43", s) ||
           occursin("NOAA43", s) ||
           occursin("3TM", s) ||
           occursin("3TS", s)

        return "N43"
    end

    error("Could not infer P-3 aircraft from: $source")
end


"""
    p3_dbz_offset(source; offsets=DEFAULT_P3_DBZ_OFFSETS)

Return the configured reflectivity correction for a NOAA P-3
aircraft identified from `source`.
"""
function p3_dbz_offset(
    source::AbstractString;
    offsets::AbstractDict = DEFAULT_P3_DBZ_OFFSETS,
)
    aircraft = infer_p3_aircraft(source)

    haskey(offsets, aircraft) ||
        error("No DBZ offset provided for aircraft $aircraft")

    return offsets[aircraft]
end


function _find_range_variable(ds)
    for name in ("range", "Range", "RANGE")
        haskey(ds, name) && return name
    end

    error("Could not find range variable in CfRadial file.")
end


function _attr_is_true(value)
    value === true && return true
    lowercase(strip(string(value))) == "true"
end


function _dbz_offset_already_applied(ds)
    # Current canonical metadata.
    if haskey(ds.attrib, "ronin_p3_dbz_offset_applied") &&
       _attr_is_true(ds.attrib["ronin_p3_dbz_offset_applied"])

        return true
    end

    # Backwards compatibility with the first DBZ-offset implementation.
    if haskey(ds.attrib, "ronin_dbz_offset_corrected") &&
       _attr_is_true(ds.attrib["ronin_dbz_offset_corrected"])

        return true
    end

    return false
end


# Packing of an integer-typed variable: `(scale, offset, fill)`, or `nothing`
# when the variable is not stored as scaled integers.
function _packing(g, varname)
    T = eltype(NCDatasets.variable(g, varname))
    T <: Integer || return nothing
    attrib = g[varname].attrib
    (haskey(attrib, "scale_factor") || haskey(attrib, "add_offset")) || return nothing
    scale = haskey(attrib, "scale_factor") ? attrib["scale_factor"] : 1.0
    offset = haskey(attrib, "add_offset") ? attrib["add_offset"] : 0.0
    fill = haskey(attrib, "_FillValue") ? attrib["_FillValue"] : nothing
    return (; T, scale, offset, fill)
end


# Packed integer for `x`, before any range check.
_packed_value(x, scale, offset) = round((Float64(x) - Float64(offset)) / Float64(scale))


# True when every valid value can be stored with the given packing without
# overflowing the integer type or landing on the fill value.
function _fits_packing(vals, pk)
    lo, hi = Float64(typemin(pk.T)), Float64(typemax(pk.T))
    for x in vals
        ismissing(x) && continue
        p = _packed_value(x, pk.scale, pk.offset)
        (isfinite(p) && lo <= p <= hi) || return false
        pk.fill !== nothing && p == Float64(pk.fill) && return false
    end
    return true
end


# New `(scale, offset)` that span the valid values of `vals` over the integer
# type's range, keeping the fill value free. Attribute types are preserved.
function _repack_params(vals, pk)
    valid = [Float64(x) for x in vals if !ismissing(x) && isfinite(Float64(x))]
    lo, hi = extrema(valid)
    pmin, pmax = Int64(typemin(pk.T)) + 1, Int64(typemax(pk.T)) - 1
    if pk.fill !== nothing && pmin <= pk.fill <= pmax
        # Unusual fill value inside the range: use the larger side of it.
        pk.fill >= 0 ? (pmax = Int64(pk.fill) - 1) : (pmin = Int64(pk.fill) + 1)
    end
    scale = hi > lo ? (hi - lo) / (pmax - pmin) : Float64(pk.scale)
    offset = lo - pmin * scale
    S = pk.scale isa AbstractFloat ? typeof(pk.scale) : Float64
    O = pk.offset isa AbstractFloat ? typeof(pk.offset) : Float64
    return (; scale = S(scale), offset = O(offset), pmin, pmax)
end


# Corrected DBZ for one sweep (`g` is the file root for CfRadial 1 or a
# `/sweep_NNNN` group for CfRadial 2). Nothing is written here. Returns the
# corrected, unpacked array and, when the existing integer packing cannot hold
# it, the new packing to use.
function _corrected_dbz(g, offset_db, inner_km, where::AbstractString)
    haskey(g, "DBZ") ||
        error("DBZ field not found in file: $where")

    range_name = _find_range_variable(g)
    range_var = g[range_name]
    ranges = range_var[:]

    finite_ranges = [
        Float64(r)
        for r in ranges
        if !ismissing(r) && isfinite(Float64(r))
    ]

    isempty(finite_ranges) &&
        error("No finite range values found in file: $where")

    # Prefer the range-variable units when available. Fall back
    # to magnitude for files without usable units metadata.
    units = haskey(range_var.attrib, "units") ?
        lowercase(string(range_var.attrib["units"])) : ""

    inner_limit =
        occursin("km", units) ? inner_km :
        (
            occursin("meter", units) ||
            occursin("metre", units) ||
            units == "m"
        ) ? inner_km * 1000 :
        maximum(finite_ranges) > 1000 ?
            inner_km * 1000 :
            inner_km

    range_indices = findall(
        r -> !ismissing(r) &&
             isfinite(Float64(r)) &&
             Float64(r) <= inner_limit,
        ranges,
    )

    dbz_var = g["DBZ"]
    range_axis = findfirst(==(range_name), dimnames(dbz_var))

    range_axis === nothing &&
        error(
            "DBZ does not use range dimension " *
            "'$range_name' in file: $where"
        )

    # Read with one Colon per dimension. `dbz_var[:]` would return a
    # flattened vector, so the range indices would only hit the first ray.
    all_dims = ntuple(_ -> Colon(), ndims(dbz_var))
    dbz = dbz_var[all_dims...]

    idx = ntuple(
        i -> i == range_axis ? range_indices : Colon(),
        ndims(dbz),
    )

    sub = dbz[idx...]

    for I in eachindex(sub)
        x = sub[I]

        if !ismissing(x) &&
           isfinite(Float64(x)) &&
           Float64(x) > -9000

            sub[I] = x + offset_db
        end
    end

    dbz[idx...] = sub

    # Adding the offset can exceed what the stored integer packing can hold.
    # Clipping would corrupt the strongest echoes, so repack instead.
    pk = _packing(g, "DBZ")
    repack = (pk === nothing || _fits_packing(dbz, pk)) ?
        nothing : (; pk..., _repack_params(dbz, pk)...)

    return (; dbz, repack)
end


# Write one sweep's corrected DBZ into `g`.
function _write_corrected_dbz!(g, corrected)
    dbz_var = g["DBZ"]
    all_dims = ntuple(_ -> Colon(), ndims(dbz_var))

    if corrected.repack === nothing
        dbz_var[all_dims...] = corrected.dbz
        return nothing
    end

    # Write the packed integers through the raw variable: the handle above
    # still carries the old packing.
    rp = corrected.repack
    packed = Array{rp.T}(undef, size(corrected.dbz))

    for I in eachindex(corrected.dbz)
        x = corrected.dbz[I]
        packed[I] = (ismissing(x) || !isfinite(Float64(x))) ?
            rp.T(rp.fill) :
            rp.T(clamp(_packed_value(x, rp.scale, rp.offset), rp.pmin, rp.pmax))
    end

    dbz_var.attrib["scale_factor"] = rp.scale
    dbz_var.attrib["add_offset"] = rp.offset
    NCDatasets.variable(g, "DBZ")[all_dims...] = packed
    return nothing
end


"""
    apply_p3_dbz_offset!(
        file;
        aircraft=nothing,
        inner_km=P3_DBZ_INNER_KM,
        offsets=DEFAULT_P3_DBZ_OFFSETS,
        skip_if_already_applied=true,
    )

Apply the NOAA P-3 aircraft-specific reflectivity correction
directly to a CfRadial file.

Default corrections:
- N42: +9 dBZ
- N43: +5 dBZ
- correction is restricted to radar range <= 5.6 km

If `aircraft` is omitted, the aircraft is inferred from the file name
(not its directory). An explicit `aircraft` may be a tail number or any
string [`infer_p3_aircraft`](@ref) recognizes, such as a case directory.

The same file layouts as [`composite_QC`](@ref) are handled: flat
CfRadial 1 files, and CfRadial 2 files, where every `/sweep_NNNN` group
is corrected. Ragged-array (`n_points`) files and other unsupported
layouts are skipped with a warning.

`DBZ` stored as scaled integers keeps its packing when the corrected
values fit. Otherwise `scale_factor` and `add_offset` are recomputed so
that no value is clipped.

The file is replaced only once every sweep has been corrected, so a
failure leaves it exactly as it was.

Returns `true` if the correction was applied, and `false` if the file was
skipped: already marked as corrected, or an unsupported layout.
"""
function apply_p3_dbz_offset!(
    file::AbstractString;
    aircraft::Union{Nothing,AbstractString} = nothing,
    inner_km::Real = P3_DBZ_INNER_KM,
    offsets::AbstractDict = DEFAULT_P3_DBZ_OFFSETS,
    skip_if_already_applied::Bool = true,
)
    # Only the file name: a directory such as `N42_N43_2022` would otherwise
    # decide the aircraft.
    aircraft_id = aircraft === nothing ?
        infer_p3_aircraft(basename(file)) :
        infer_p3_aircraft(aircraft)

    haskey(offsets, aircraft_id) ||
        error("No DBZ offset provided for aircraft $aircraft_id")

    offset_db = offsets[aircraft_id]

    # Work out every sweep's correction before changing anything.
    corrected = NCDataset(file) do ds
        layout, _ = _detect_cfrad_layout(ds)

        if layout == :ragged || layout == :unsupported
            _warn_unsupported_cfrad(layout, file)
            return nothing
        end

        if skip_if_already_applied &&
           _dbz_offset_already_applied(ds)

            println(
                "DBZ offset already applied; skipping $(basename(file))"
            )
            return nothing
        end

        return [
            _corrected_dbz(
                v.data, offset_db, inner_km,
                isempty(v.sweep_name) ? file : "$(file):/$(v.sweep_name)",
            )
            for v in sweep_views(ds)
        ]
    end

    corrected === nothing && return false

    if isempty(corrected)
        printstyled(
            "WARNING: no sweeps found in $(file); skipping P-3 DBZ offset\n",
            color = :yellow,
        )
        return false
    end

    # Correct a copy and move it into place, so the file is never left with
    # some sweeps corrected and no marker.
    target = realpath(file)
    tmp = tempname(dirname(target); cleanup = false)

    try
        cp(target, tmp)

        NCDataset(tmp, "a") do ds
            for (v, c) in zip(sweep_views(ds), corrected)
                _write_corrected_dbz!(v.data, c)
            end

            # Canonical metadata.
            ds.attrib["ronin_p3_dbz_offset_applied"] = "true"
            ds.attrib["ronin_p3_dbz_offset_aircraft"] = aircraft_id
            ds.attrib["ronin_p3_dbz_offset_db"] = offset_db
            ds.attrib["ronin_p3_dbz_offset_inner_km"] = inner_km
            ds.attrib["ronin_p3_dbz_offset_time_utc"] =
                string(Dates.now(Dates.UTC))

            # Preserve compatibility with files/tools using the original
            # DBZ-offset metadata name.
            ds.attrib["ronin_dbz_offset_corrected"] = "true"
        end

        mv(tmp, target; force = true)
    catch
        rm(tmp; force = true)
        rethrow()
    end

    println(
        "Applied P-3 DBZ offset to $(basename(file)): " *
        "$aircraft_id +$(offset_db) dB inside $(inner_km) km"
    )

    return true
end


"""
    apply_p3_dbz_offset!(files; kwargs...)

Apply the P-3 DBZ correction to each file in `files`.

Returns one Boolean result per input file.
"""
function apply_p3_dbz_offset!(
    files::AbstractVector{<:AbstractString};
    kwargs...,
)
    return [
        apply_p3_dbz_offset!(file; kwargs...)
        for file in files
    ]
end
