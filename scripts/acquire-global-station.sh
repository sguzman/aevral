#!/usr/bin/env bash
# C019: preserve the exact 2022/2025 probe bytes; acquire only missing annual slices.
set -euo pipefail
[[ $# == 3 ]] || exit 2
station="$1"; network="$2"; root="$3"
[[ "$station" =~ ^[A-Z0-9]{3,8}$ && "$network" =~ ^[A-Z_]{2,4}_ASOS$ ]] || exit 2
cd "$root"
sha256sum -c SHA256SUMS
mv SHA256SUMS probe.sha256
jq -e --arg s "$station" --arg n "$network" '.properties.sid==$s and .properties.network==$n' station.json >/dev/null
validate() {
  awk -F, -v s="$station" -v y="$2" '
    /^#/ || /^$/ {next}
    !h {for(i=1;i<=NF;i++){gsub(/\r$/,"",$i);if($i in c)exit 2;c[$i]=i}
      if(!("station" in c)||!("valid" in c)||!("tmpf" in c)||!("dwpf" in c)||!("alti" in c)||!("drct" in c)||!("sknt" in c))exit 2;h=NF;next}
    NF!=h || $(c["station"])!=s || substr($(c["valid"]),1,4)!=y {exit 2}
    {n++}
    END{if(!h)exit 2;print n+0}
  ' "$1"
}
for y in $(seq 2015 2025); do
  f="$station-$y.csv"
  url="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?network=$network&station=$station&data=tmpf&data=dwpf&data=relh&data=drct&data=sknt&data=alti&data=mslp&tz=Etc/UTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3&year1=$y&month1=1&day1=1&year2=$((y+1))&month2=1&day2=1"
  if [[ -e "$f" ]]; then
    test -s "$f.url" && test -s "$f.retrieved"
    test "$(cat "$f.url")" = "$url"
  else
    sleep 5
    curl -fsSL --retry 4 --retry-all-errors --retry-delay 10 --max-time 180 "$url" -o "$f.tmp"
    validate "$f.tmp" "$y" >/dev/null
    mv "$f.tmp" "$f"
    printf '%s\n' "$url" > "$f.url"
    date -u +%FT%TZ > "$f.retrieved"
  fi
  count=$(validate "$f" "$y")
  printf 'annual,%s,%s,%s\n' "$station" "$y" "$count" | tee -a annual.csv
done
find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
