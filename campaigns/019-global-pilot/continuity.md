# C019 physical station continuity review — provisional, before fitting

Reviewed 2026-11-28. Provider identity and reported archive spans do not prove unchanged sensor siting. This is an airport-series forecasting experiment, not a homogenized climate trend study. Never combine aliases or sources. Preserve and disclose station changes and unresolved siting uncertainty.

## Archived IEM registry evidence

All ten original successful stations have a unique provider ID, coordinates and a reported archive start no later than 2015; PHNL is additionally confirmed by the corrected HI_ASOS probe. See results/C019/probe. NZAA is explicitly listed by IEM under NF__ASOS (not NZ__ASOS), archive start 2000-01-07, coordinates -37.0081,174.7917 latitude/longitude, elevation 7m. Sources:
- https://www.mesonet.agron.iastate.edu/sites/site.php?network=NF__ASOS&station=NZAA
- https://www.mesonet.agron.iastate.edu/sites/networks.php?network=NF__ASOS&station=NZDN

## Lima / Callao: elevated continuity uncertainty

IEM SPJC metadata identifies Jorge Chavez Intl at -12.0233,-77.108, elevation13m, archive start 1960. CORPAC identifies the principal aeronautical meteorology office as SPJC, while its 2021 publication calls the same airport SPIM. The airport also underwent major terminal/runway operational transition in 2025. Neither airport-name continuity nor a matching identifier proves the weather sensor stayed in place. Do not merge SPIM files into SPJC or assert a homogeneous physical sensor record. Review annual availability and quarter coverage, and seek explicit sensor/observing-site history before locking SPJC. If physical identity remains materially unresolved, record exclusion or limitation before fitting, not after seeing errors.

Sources:
- https://meteorologia.corpac.gob.pe/app/Meteorologia/somos/ServicioMet.php
- https://www.gob.pe/institucion/corpac/informes-publicaciones/3598158-meteorologia-aeronautica
- https://www.gob.pe/institucion/corpac/noticias/1178961-corpac-personal-y-equipos-listos-para-operar-pistas-y-torre-de-control-del-nuevo-aeropuerto-jorge-chavez

## Further history check

NOAA HOMR documents station history, locations and instrumentation, with most extensive coverage for US sites: https://www.ncei.noaa.gov/products/land-based-station/station-histories . Use provider GHCNH IDs and documented station-history sources where available. For international series, report missing relocation history explicitly; no unsupported assertion of sensor immobility. Eligibility is not frozen yet.

## Final pre-fit review (2026-11-28)

The archived [NOAA HOMR responses](../../results/C019/history/) were reviewed before any C019 model fit. Accept documented compatible within-airport changes under the same observing-series identity; this is a forecast of the operational series, not a fixed-sensor climatology. Do not claim exact physical immobility. Exclude a material unresolved identity/continuity risk before looking at errors.

| ICAO | HOMR record | Decision / limitation |
|---|---|---|
| KSAN | 10001444 | Accept; reported coordinates unchanged throughout interval, precision updates only. |
| PHNL | 20023537 | Accept; same ICAO/WBAN/GHCND, 2021-11-22 bulk ASOS configuration metadata update to primary DCP, longitude changes from -157.9294 to -157.93946. Primary/secondary DCPs documented; exact physical change date not inferred. |
| SPJC | No exact ICAO match | Exclude conservatively: 2025 terminal/runway transition plus missing direct sensor history and historical SPIM alias. Excellent numerical coverage does not establish continuity. Do not substitute or merge SPIM. |
| LPMA | 30151212 | Accept; matching GHCNH identity and one reported coordinate pair since 2004. Limited equipment history. |
| WSSS | 30106028 and 30143277 | Accept with explicit ambiguity: both Changi airport records share ICAO and WMO; 30106028 has IGRA identifier and ends 2022-08-27, 30143277 has the exact IEM GHCNH ID SNI0000WSSS and extends through assessment. IEM coordinates agree with the older record, so exact sensor attribution remains uncertain. Use only original IEM WSSS routine surface series, never combine NOAA records. |
| KPHX | 20001019 | Accept; same station, 2017 precision and 2021 ASOS configuration updates; small reported coordinate changes, separate daily backup equipment not imported. |
| SEQM | 30138319 | Accept; matching GHCNH, current airport since 2013, one reported coordinate pair, no old Quito airport data imported. |
| KORD | 10003214 | Accept as documented compatible relocation on same airport property, not fixed-sensor series. NOAA remarks dated 2023-09-15 document 2.4-mile south ASOS move; coordinates change in history effective 2018-03-01. Distinguish report/coordinate dates; no inferred exact move date. |
| NZAA | 30151541 | Accept; same ICAO/GHCNH, one reported coordinate pair and elevation across interval; limited equipment history. |
| SCAR, VRMM, HKMO | Not needed for inclusion | Exclude on frozen numerical coverage thresholds regardless of physical continuity. |

No forecast scores were produced or viewed before these decisions. The conservative SPJC exclusion leaves coastal-desert P13 slot empty (SCAR also fails coverage). This pilot cannot establish that coastal-desert climates are less predictable, since neither passes the combined gate. Retain all twelve locations and source evidence in the report. Any future sensitivity run on excluded stations requires separately approved scope.
