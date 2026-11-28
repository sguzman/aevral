#!/usr/bin/env bash
# C019: audit a completed P13 export against immutable raw observations.
set -euo pipefail
icao="$1"; fit_id="$2"; fit_digest="$3"; out="$4"
row=$(awk -F, -v s="$icao" '$1==s{print}' campaigns/019-global-pilot/cohort-lock.csv)
IFS=, read -r station provider source_id source_digest train matched numerical_mlp numerical_p13 fit_mlp fit_p13 decision <<< "$row"
test "$station" = "$icao" && test "$fit_p13" = true && test "$decision" = accepted
download() {
  [[ "$2" =~ ^[a-f0-9]{64}$ ]]
  mkdir -p "$3"
  gh api "repos/$GITHUB_REPOSITORY/actions/artifacts/$1/zip" > "$3.zip"
  echo "$2  $3.zip" | sha256sum -c -
  unzip -q "$3.zip" -d "$3"
}
mkdir -p "$out"
download "$fit_id" "$fit_digest" "fit-$icao"
download "$source_id" "$source_digest" "source-$icao"
dir="fit-$icao/assessment"
(cd "$dir" && sha256sum -c SHA256SUMS)
(cd "source-$icao" && sha256sum -c SHA256SUMS && sha256sum -c probe.sha256)
cmp "$dir/source.sha256" "source-$icao/SHA256SUMS"
cmp "$dir/cohort-lock.csv" campaigns/019-global-pilot/cohort-lock.csv
test "$(cat "$dir/commit.txt")" = 8ecb4491d915fe084992e7b18f9beeaa853aee9a
./audit "source-$icao" "$provider" "$dir" p13 "$matched" "$train" "results/C019/coverage/$icao/coverage.csv" > "$out/audit.log" 2>&1 || { cat "$out/audit.log"; exit 1; }
cat "$out/audit.log"
cmp "$dir/climatology.csv" "results/C019/assessment/mlp/$icao/climatology.csv"
for file in metrics.csv quarter-metrics.csv; do
  diff <(grep -E '^(daily|persistence|climatology),' "$dir/$file") <(grep -E '^(daily|persistence|climatology),' "results/C019/assessment/mlp/$icao/$file")
done
cp "$dir"/{metrics.csv,quarter-metrics.csv,climatology.csv,SHA256SUMS,source.sha256,commit.txt,fit.log} "$out/"
printf '%s,%s,%s\n' "$icao" "$fit_id" "$fit_digest" > "$out/assessment-artifact.csv"
grep -E '^(p13|daily|persistence|climatology),0,' "$out/metrics.csv"
(cd "$out" && find . -type f ! -name EVIDENCE.sha256 -print0 | sort -z | xargs -0 sha256sum > EVIDENCE.sha256 && sha256sum -c EVIDENCE.sha256)
