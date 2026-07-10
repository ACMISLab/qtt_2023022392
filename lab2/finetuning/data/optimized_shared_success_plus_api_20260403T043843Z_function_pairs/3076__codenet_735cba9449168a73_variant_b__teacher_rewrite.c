/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3076
 * Dataset record id: teacher::codenet_735cba9449168a73_variant_b::grounded_direct_v1
 * sample_id: codenet_735cba9449168a73_variant_b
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
int reduce_common_factors_in_blocks(const int *src, int rows, int cols, int block_h, int block_w, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * cols + c] = src[r * cols + c];
        }
    }

    int reduced_blocks = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            unsigned int max_abs = 0U;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int v = dst[r * cols + c];
                    unsigned int av = (unsigned int)(v < 0 ? -(long long)v : (long long)v);
                    if (av > max_abs) {
                        max_abs = av;
                    }
                }
            }

            if (max_abs < 2U) {
                continue;
            }

            unsigned int d = 2U;
            int changed = 0;

            while (d <= max_abs) {
                int all_divisible = 1;

                for (int r = br; r < r_end && all_divisible; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        int v = dst[r * cols + c];
                        if (v != 0 && (v % (int)d) != 0) {
                            all_divisible = 0;
                            break;
                        }
                    }
                }

                if (all_divisible) {
                    for (int r = br; r < r_end; ++r) {
                        for (int c = bc; c < c_end; ++c) {
                            int idx = r * cols + c;
                            if (dst[idx] != 0) {
                                dst[idx] /= (int)d;
                            }
                        }
                    }
                    changed = 1;

                    max_abs = 0U;
                    for (int r = br; r < r_end; ++r) {
                        for (int c = bc; c < c_end; ++c) {
                            int v = dst[r * cols + c];
                            unsigned int av = (unsigned int)(v < 0 ? -(long long)v : (long long)v);
                            if (av > max_abs) {
                                max_abs = av;
                            }
                        }
                    }

                    if (max_abs < 2U) {
                        break;
                    }
                } else {
                    ++d;
                }
            }

            if (changed) {
                ++reduced_blocks;
            }
        }
    }

    return reduced_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_common_factors_in_blocks(const int *src, int rows, int cols, int block_h, int block_w,
                                   int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    const int total = rows * cols;
    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(src32 + i, vl);
        __riscv_vse32_v_i32m1(dst32 + i, v, vl);
        i += (int)vl;
    }

    int reduced_blocks = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            unsigned int max_abs = 0U;
            for (int r = br; r < r_end; ++r) {
                const int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int v = dst32[base + c];
                    unsigned int av = (unsigned int)(v < 0 ? -(long long)v : (long long)v);
                    if (av > max_abs) {
                        max_abs = av;
                    }
                }
            }

            if (max_abs < 2U) {
                continue;
            }

            unsigned int d = 2U;
            int changed = 0;

            while (d <= max_abs) {
                int all_divisible = 1;
                int d_int = (int)d;

                for (int r = br; r < r_end && all_divisible; ++r) {
                    int idx = r * cols + bc;
                    int row_len = c_end - bc;

                    for (int c = 0; c < row_len; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(row_len - c));
                        vint32m1_t vv = __riscv_vle32_v_i32m1(dst32 + idx + c, vl);

                        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vv, 0, vl);
                        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vv, d_int, vl);
                        vbool32_t mrem = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
                        vbool32_t mbad = __riscv_vmand_mm_b32(mnz, mrem, vl);

                        if (__riscv_vfirst_m_b32(mbad, vl) >= 0) {
                            all_divisible = 0;
                            break;
                        }

                        c += (int)vl;
                    }
                }

                if (all_divisible) {
                    for (int r = br; r < r_end; ++r) {
                        int idx = r * cols + bc;
                        int row_len = c_end - bc;

                        for (int c = 0; c < row_len; ) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(row_len - c));
                            vint32m1_t vv = __riscv_vle32_v_i32m1(dst32 + idx + c, vl);
                            vint32m1_t vq = __riscv_vdiv_vx_i32m1(vv, d_int, vl);
                            __riscv_vse32_v_i32m1(dst32 + idx + c, vq, vl);
                            c += (int)vl;
                        }
                    }

                    changed = 1;

                    max_abs = 0U;
                    for (int r = br; r < r_end; ++r) {
                        const int base = r * cols;
                        for (int c = bc; c < c_end; ++c) {
                            int v = dst32[base + c];
                            unsigned int av = (unsigned int)(v < 0 ? -(long long)v : (long long)v);
                            if (av > max_abs) {
                                max_abs = av;
                            }
                        }
                    }

                    if (max_abs < 2U) {
                        break;
                    }
                } else {
                    ++d;
                }
            }

            if (changed) {
                ++reduced_blocks;
            }
        }
    }

    return reduced_blocks;
}
