#!/usr/bin/env bash
# Bounded P04 spatial neighbors only; raw data stays in CI artifacts.
set -euo pipefail
root="${1:?output directory}"
mkdir -p "$root"
printf 'icao,provider,year,start,end,rows,sha256,status\n' > "$root/inventory.csv"
for row in 'KTIW TIW WA_ASOS 2015' 'KPWT PWT WA_ASOS 2015' 'KTCM TCM WA_ASOS 2015' 'KPLU PLU WA_ASOS 2015' 'KPWK PWK IL_ASOS 2015' 'KMDW MDW IL_ASOS 2015' 'KDPA DPA IL_ASOS 2015' 'KLOT LOT IL_ASOS 2015'; do
  read -r icao station network first <<< "$row"
  mkdir -p "$root/$icao"
  for y in $(seq "$first" 2025); do
    ey=$((y+1)); em=1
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
test "$(wc -l < "$root/inventory.csv")" -eq 89
