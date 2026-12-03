#!/usr/bin/env bash
# Bounded C024 extension only; raw data stays in CI artifacts.
set -euo pipefail
root="${1:?output directory}"
mkdir -p "$root"
printf 'icao,provider,year,start,end,rows,sha256,status\n' > "$root/inventory.csv"
for row in 'KLGA LGA NY_ASOS 2015' 'KMIA MIA FL_ASOS 2015' 'KDEN DEN CO_ASOS 2015' 'KLAX LAX CA_ASOS 2026' 'PHNL PHNL HI_ASOS 2026' 'KPHX PHX AZ_ASOS 2026' 'KORD ORD IL_ASOS 2026' 'WSSS WSSS SG__ASOS 2026' 'NZAA NZAA NF__ASOS 2026'; do
  read -r icao station network first <<< "$row"
  mkdir -p "$root/$icao"
  for y in $(seq "$first" 2026); do
    ey=$((y+1)); em=1
    if [[ "$y" == 2026 ]]; then ey=2026; em=11; fi
    start="$y-01-01"; end=$(printf '%04d-%02d-01' "$ey" "$em")
    f="$root/$icao/$station-$y.csv"
    url="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?network=$network&station=$station&data=tmpf&data=dwpf&data=relh&data=drct&data=sknt&data=alti&data=mslp&tz=Etc/UTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3&year1=$y&month1=1&day1=1&year2=$ey&month2=$em&day2=1"
    printf '%s\n' "$url" > "$f.url"
    date -u +%FT%TZ > "$f.retrieved"
    sleep 5
    if ! curl -fsSL --retry 1 --retry-delay 10 --max-time 180 "$url" -o "$f.tmp"; then
      printf '%s,%s,%s,%s,%s,,,provider-error\n' "$icao" "$station" "$y" "$start" "$end" >> "$root/inventory.csv"
      rm -f "$f.tmp"; continue
    fi
    if ! count=$(awk -F, -v s="$station" -v lo="$start" -v hi="$end" '
      /^#/ || /^\r?$/ {next}
      !h {for(i=1;i<=NF;i++){gsub(/\r$/,"",$i);if($i in c){bad=1;exit 2};c[$i]=i}
        if(!("station" in c)||!("valid" in c)||!("tmpf" in c)||!("dwpf" in c)||!("alti" in c)||!("drct" in c)||!("sknt" in c)){bad=1;exit 2};h=NF;next}
      NF!=h || $(c["station"])!=s || substr($(c["valid"]),1,10)<lo || substr($(c["valid"]),1,10)>=hi || $(c["valid"]) !~ /^[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9] [0-9][0-9]:[0-9][0-9]$/ {bad=1;exit 2}
      {n++}
      END{if(bad||!h||!n)exit 2;print n}
    ' "$f.tmp"); then
      printf '%s,%s,%s,%s,%s,,,invalid-response\n' "$icao" "$station" "$y" "$start" "$end" >> "$root/inventory.csv"
      rm -f "$f.tmp"; continue
    fi
    mv "$f.tmp" "$f"
    digest=$(sha256sum "$f" | cut -d' ' -f1)
    printf '%s,%s,%s,%s,%s,%s,%s,valid\n' "$icao" "$station" "$y" "$start" "$end" "$count" "$digest" | tee -a "$root/inventory.csv"
  done
done
(cd "$root" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && sha256sum -c SHA256SUMS)
test "$(wc -l < "$root/inventory.csv")" -eq 43
