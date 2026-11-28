#!/usr/bin/env bash
# C019 gate 1: metadata and two immutable annual report_type=3 samples. No fitting.
set -euo pipefail
[[ $# == 4 ]] || exit 2
icao="$1"; station="$2"; network="$3"; root="$4"
[[ "$icao" =~ ^[A-Z]{4}$ && "$station" =~ ^[A-Z0-9]{3,8}$ && "$network" =~ ^[A-Z_]{2,4}_ASOS$ ]] || exit 2
mkdir -p "$root"
cd "$root"
metadata="https://mesonet.agron.iastate.edu/geojson/network.py?network=$network"
curl -fsSL --retry 2 --max-time 120 "$metadata" -o network.geojson
printf '%s\n' "$metadata" > network.url
jq -e --arg s "$station" '[.features[]|select(.properties.sid==$s or .id==$s)]|if length==1 then .[0] else error("station missing or ambiguous") end' network.geojson > station.json
cat station.json
for y in 2022 2025; do
  f="$station-$y.csv"
  url="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?network=$network&station=$station&data=tmpf&data=dwpf&data=relh&data=drct&data=sknt&data=alti&data=mslp&tz=Etc/UTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3&year1=$y&month1=1&day1=1&year2=$((y+1))&month2=1&day2=1"
  printf '%s\n' "$url" > "$f.url"
  date -u +%FT%TZ > "$f.retrieved"
  if ! curl -fsSL --retry 2 --max-time 180 "$url" -o "$f"; then
    echo "probe,$icao,$y,provider-error" | tee -a status.csv
    continue
  fi
  # Count rows only after verifying schema and every identity/date; header-only means no reports.
  if count=$(awk -F, -v s="$station" -v y="$y" '
    /^#/ || /^$/ {next}
    !h {for(i=1;i<=NF;i++){gsub(/\r$/,"",$i);if($i in c)exit 2;c[$i]=i}
      if(!("station" in c)||!("valid" in c)||!("tmpf" in c)||!("dwpf" in c)||!("alti" in c)||!("drct" in c)||!("sknt" in c))exit 2;h=NF;next}
    NF!=h || $(c["station"])!=s || substr($(c["valid"]),1,4)!=y {exit 2}
    {n++}
    END{if(!h)exit 2;print n+0}
  ' "$f"); then
    echo "probe,$icao,$y,valid,$count" | tee -a status.csv
  else
    echo "probe,$icao,$y,invalid-response" | tee -a status.csv
  fi
done
find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
