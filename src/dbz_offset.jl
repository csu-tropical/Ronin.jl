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

If `aircraft` is omitted, the aircraft is inferred from `file`.

Returns `true` if the correction was applied and `false` if the
file was already marked as corrected and was skipped.
"""
function apply_p3_dbz_offset!(
    file::AbstractString;
    aircraft::Union{Nothing,AbstractString} = nothing,
    inner_km::Real = P3_DBZ_INNER_KM,
    offsets::AbstractDict = DEFAULT_P3_DBZ_OFFSETS,
    skip_if_already_applied::Bool = true,
)
    aircraft_id = aircraft === nothing ?
        infer_p3_aircraft(file) :
        infer_p3_aircraft(aircraft)

    haskey(offsets, aircraft_id) ||
        error("No DBZ offset provided for aircraft $aircraft_id")

    offset_db = offsets[aircraft_id]

    applied = NCDataset(file, "a") do ds

        if skip_if_already_applied &&
           _dbz_offset_already_applied(ds)

            println(
                "DBZ offset already applied; skipping $(basename(file))"
            )
            return false
        end

        haskey(ds, "DBZ") ||
            error("DBZ field not found in file: $file")

        range_name = _find_range_variable(ds)
        range_var = ds[range_name]
        ranges = range_var[:]

        finite_ranges = [
            Float64(r)
            for r in ranges
            if !ismissing(r) && isfinite(Float64(r))
        ]

        isempty(finite_ranges) &&
            error("No finite range values found in file: $file")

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

        dbz_var = ds["DBZ"]
        dbz_dims = dimnames(dbz_var)

        range_axis = findfirst(==(range_name), dbz_dims)

        range_axis === nothing &&
            error(
                "DBZ does not use range dimension " *
                "'$range_name' in file: $file"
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
        dbz_var[all_dims...] = dbz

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

        return true
    end

    if applied
        println(
            "Applied P-3 DBZ offset to $(basename(file)): " *
            "$aircraft_id +$(offset_db) dB inside $(inner_km) km"
        )
    end

    return applied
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
