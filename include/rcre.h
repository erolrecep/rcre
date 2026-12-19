/**
 * @file rcre.h
 * @brief RCRE: Recep's Code Run Everywhere — Backward-Compatible Umbrella Header
 *
 * Includes the standalone Layer 0 core (`rcre_core.h`) followed by all modular
 * feature headers (each guarded by RCRE_NO_<MODULE>).
 *
 * New code and FFI bindings should prefer including `rcre_core.h` plus only
 * the specific feature headers they need (e.g. `rcre_cv.h`, `rcre_ml.h`).
 *
 * The library and ABI versions are defined solely by RCRE_VERSION_* and
 * RCRE_ABI_VERSION in `rcre_core.h` (single source of truth).
 */

#ifndef RCRE_H
#define RCRE_H

#include "rcre_core.h"

/* Layer 1 — Foundational Primitives */
#ifndef RCRE_NO_STR
#include "rcre_str.h"
#endif

#ifndef RCRE_NO_RNG
#include "rcre_rng.h"
#endif

#ifndef RCRE_NO_MATH
#include "rcre_math.h"
#endif

#ifndef RCRE_NO_ZARR
#include "rcre_zarr.h"
#endif

#ifndef RCRE_NO_IO
#include "rcre_io.h"
#endif

/* Layer 2 — Domain Engines */
#ifndef RCRE_NO_CV
#include "rcre_cv.h"
#endif

#ifndef RCRE_NO_LINALG
#include "rcre_linalg.h"
#endif

#ifndef RCRE_NO_HPC
#include "rcre_hpc.h"
#endif

#ifndef RCRE_NO_ML
#include "rcre_ml.h"
#endif

#ifndef RCRE_NO_CODEC
#include "rcre_codec.h"
#endif

#ifndef RCRE_NO_DF
#include "rcre_df.h"
#endif

#ifndef RCRE_NO_STAT
#include "rcre_stat.h"
#endif

#ifndef RCRE_NO_PREP
#include "rcre_prep.h"
#endif

#ifndef RCRE_NO_METRIC
#include "rcre_metric.h"
#endif

#ifndef RCRE_NO_VIS_DS
#include "rcre_vis_ds.h"
#endif

/* Layer 3 — Deep Learning & Generative AI */
#ifndef RCRE_NO_AUTOGRAD
#include "rcre_autograd.h"
#endif

#ifndef RCRE_NO_TRANSFORMER
#include "rcre_transformer.h"
#endif

#ifndef RCRE_NO_LLM
#include "rcre_llm.h"
#endif

#ifndef RCRE_NO_GEN
#include "rcre_gen.h"
#endif

#endif /* RCRE_H */
