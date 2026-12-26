#ifndef __SD_BACKEND_FIT_H__
#define __SD_BACKEND_FIT_H__

#include "ggml.h"

namespace sd {
    struct TilingConfig;
}

namespace sd::backend_fit {

    // A positive minimum keeps spatial retries at or above that many latent
    // tokens per axis, for decoders that only support larger tiles.
    bool can_retry_vae_tiling(const sd::TilingConfig& tiling_params,
                              bool prefer_temporal_tiling,
                              int latent_tile_size_w,
                              int latent_tile_size_h,
                              int scale_factor,
                              int min_latent_tile_size = 0);

    bool prepare_vae_tiling_retry(sd::TilingConfig& tiling_params,
                                  bool prefer_temporal_tiling,
                                  ggml_status status,
                                  int latent_tile_size_w,
                                  int latent_tile_size_h,
                                  int scale_factor,
                                  int min_latent_tile_size = 0);

}  // namespace sd::backend_fit

#endif  // __SD_BACKEND_FIT_H__
