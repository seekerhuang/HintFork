#!/usr/bin/env bash
exec python -m hintfork infer "$@" --gpus 0,1,2,3,4,5,6,7
