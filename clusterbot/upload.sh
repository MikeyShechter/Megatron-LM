#!/bin/bash
# Upload a finished run to the private HF bucket MikeyShechter/clusterbot-runs with clusterbot/upload_run.py.
# Used by train.sh at the end of a run and by "env_check.sh upload". Needs clusterbot/env.sh sourced first.
#   bash clusterbot/upload.sh <run name> <config.yaml> <final weights dir> <train logs dir> [train.sh args]
# Buckets need huggingface_hub 2.6; the image has 1.33, so 2.6 goes into a separate --target dir that only
# this upload puts on PYTHONPATH.

# pip prints an "ERROR" about dependency conflicts with the image's packages (datasets wants hub < 2, ...): harmless,
# because the --target dir is on PYTHONPATH for this upload only.
python -m pip install -q --target "$CB_DIR/hf_hub_2.6" "huggingface_hub==2.6.0" || exit 1
# Progress bars would fill the job's stdout, of which Slack shows only 8000 characters.
HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH=$CB_DIR/hf_hub_2.6 exec python clusterbot/upload_run.py "$@"
