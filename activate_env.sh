module load anaconda3/2024.06
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /scratch/$USER/geneformer-ft/env
export HF_HOME=/scratch/$USER/geneformer-ft/hf_cache
