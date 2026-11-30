#!/bin/bash
# One results sync. MODE=daily resubmits itself 24 h later while any bsnuts-/bsbias- job remains.
#SBATCH -A grav-wave-rift
#SBATCH -p tier3
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH --time=00:20:00
cd /home/rossma/hier-reassess-20261121/runs/BS_nuts
echo "SYNC $(date) mode=$MODE tag=$TAG job $SLURM_JOB_ID"
bash sync_results.sh && echo "sync ok" || echo "sync FAILED rc=$?"
if [ "$MODE" = daily ]; then
  n=$(squeue -M sporc -u $USER -h -o "%j" | grep "^bsnuts-\|^bsbias-" | grep -v -c "sync\|probe\|nettest")
  if [ "$n" -gt 0 ]; then sbatch -M sporc --begin=now+24hours -J bsnuts-sync-daily --export=ALL,MODE=daily -o /home/rossma/hier-reassess-20261121/runs/BS_nuts/sync_%j.out sync.sbatch; else echo "no chains left; daily sync ends"; fi
fi
