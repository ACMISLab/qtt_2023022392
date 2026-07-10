/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2875
 * Dataset record id: teacher::codenet_69c54aa00fb092d4_variant_b::grounded_direct_v1
 * sample_id: codenet_69c54aa00fb092d4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int build_block_neighborhood_scores(const int *src, int rows, int cols, int mod, int *scratch, int *dst)
{
    if (!src || !scratch || !dst || rows <= 0 || cols <= 0 || mod <= 1) {
        return -1;
    }

    for (int i = 0; i < rows; ++i) {
        long long prefix = 1;
        for (int j = 0; j < cols; ++j) {
            int idx = i * cols + j;
            int v = src[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            prefix = (prefix * (v + 1)) % mod;
            scratch[idx] = (int)prefix;
        }

        long long suffix = 1;
        for (int j = cols - 1; j >= 0; --j) {
            int idx = i * cols + j;
            int v = src[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            suffix = (suffix * (v + 1 + (cols - 1 - j))) % mod;
            scratch[idx] = (scratch[idx] + (int)suffix) % mod;
        }
    }

    for (int bi = 0; bi < rows; bi += 2) {
        int i_end = bi + 2;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    long long acc = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        int row_base = ni * cols;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            acc += scratch[row_base + nj];
                            if (acc >= 8LL * mod) {
                                acc %= mod;
                            }
                        }
                    }

                    int idx = i * cols + j;
                    int center = src[idx] % mod;
                    if (center < 0) {
                        center += mod;
                    }
                    dst[idx] = (int)((acc + center * 1LL * ((i + j) % mod + 1)) % mod);
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_neighborhood_scores(const int *src, int rows, int cols, int mod, int *scratch, int *dst)
{
    if (!src || !scratch || !dst || rows <= 0 || cols <= 0 || mod <= 1) {
        return -1;
    }

    for (int i = 0; i < rows; ++i) {
        long long prefix = 1;
        for (int j = 0; j < cols; ++j) {
            int idx = i * cols + j;
            int v = src[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            prefix = (prefix * (v + 1)) % mod;
            scratch[idx] = (int)prefix;
        }

        long long suffix = 1;
        for (int j = cols - 1; j >= 0; --j) {
            int idx = i * cols + j;
            int v = src[idx] % mod;
            if (v < 0) {
                v += mod;
            }
            suffix = (suffix * (v + 1 + (cols - 1 - j))) % mod;
            scratch[idx] = (scratch[idx] + (int)suffix) % mod;
        }
    }

    const long long modll = (long long)mod;

    if (rows < 3 || cols < 3 || mod > 238609294) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                long long acc = 0;
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    int row_base = ni * cols;
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        acc += scratch[row_base + nj];
                        if (acc >= 8LL * mod) {
                            acc %= mod;
                        }
                    }
                }

                int idx = i * cols + j;
                int center = src[idx] % mod;
                if (center < 0) {
                    center += mod;
                }
                dst[idx] = (int)((acc + center * 1LL * ((i + j) % mod + 1)) % mod);
            }
        }
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        if (i > 0 && i < rows - 1) {
            for (int j = 0; j < cols; j += (cols > 1 ? (cols - 1) : 1)) {
                long long acc = 0;
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    int row_base = ni * cols;
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        acc += scratch[row_base + nj];
                        if (acc >= 8LL * mod) {
                            acc %= mod;
                        }
                    }
                }

                int idx = i * cols + j;
                int center = src[idx] % mod;
                if (center < 0) {
                    center += mod;
                }
                dst[idx] = (int)((acc + center * 1LL * ((i + j) % mod + 1)) % mod);

                if (cols <= 1) {
                    break;
                }
            }
        } else {
            for (int j = 0; j < cols; ++j) {
                long long acc = 0;
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    int row_base = ni * cols;
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        acc += scratch[row_base + nj];
                        if (acc >= 8LL * mod) {
                            acc %= mod;
                        }
                    }
                }

                int idx = i * cols + j;
                int center = src[idx] % mod;
                if (center < 0) {
                    center += mod;
                }
                dst[idx] = (int)((acc + center * 1LL * ((i + j) % mod + 1)) % mod);
            }
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            const int *r0 = scratch + (i - 1) * cols + j;
            const int *r1 = scratch + i * cols + j;
            const int *r2 = scratch + (i + 1) * cols + j;

            vint32m1_t accv = __riscv_vmv_v_x_i32m1(0, vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r0 - 1), vl), vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r0), vl), vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r0 + 1), vl), vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r1 - 1), vl), vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r1), vl), vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r1 + 1), vl), vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r2 - 1), vl), vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r2), vl), vl);
            accv = __riscv_vadd_vv_i32m1(accv, __riscv_vle32_v_i32m1((const int32_t *)(r2 + 1), vl), vl);

            vint32m1_t vacc_mod = __riscv_vrem_vx_i32m1(accv, mod, vl);

            const int32_t *psrc = (const int32_t *)(src + i * cols + j);
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(psrc, vl);
            vcenter = __riscv_vrem_vx_i32m1(vcenter, mod, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
            vcenter = __riscv_vadd_vx_i32m1_m(mneg, vcenter, mod, vl);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + j), vl);
            vidx = __riscv_vremu_vx_u32m1(vidx, (uint32_t)mod, vl);
            const vuint32m1_t vfac_u = __riscv_vadd_vx_u32m1(vidx, 1u, vl);
            const vint32m1_t vfac = __riscv_vreinterpret_v_u32m1_i32m1(vfac_u);

            const vint64m2_t vprod64 = __riscv_vwmul_vv_i64m2(vcenter, vfac, vl);
            const vint64m2_t vprod_mod = __riscv_vrem_vx_i64m2(vprod64, modll, vl);
            const vint64m2_t vacc64 = __riscv_vwmul_vx_i64m2(vacc_mod, 1, vl);
            vint64m2_t vsum64 = __riscv_vadd_vv_i64m2(vacc64, vprod_mod, vl);

            const vint64m2_t vmod64 = __riscv_vmv_v_x_i64m2(modll, vl);
            const vbool32_t mge = __riscv_vmsge_vx_i64m2_b32(vsum64, modll, vl);
            vsum64 = __riscv_vsub_vv_i64m2_m(mge, vsum64, vmod64, vl);

            const vint32m1_t vout = __riscv_vncvt_x_x_w_i32m1(vsum64, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + i * cols + j), vout, vl);

            j += (int)vl;
        }
    }

    return 0;
}
