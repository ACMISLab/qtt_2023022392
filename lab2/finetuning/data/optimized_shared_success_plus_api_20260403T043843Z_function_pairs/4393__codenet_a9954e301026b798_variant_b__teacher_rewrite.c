/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4393
 * Dataset record id: teacher::codenet_a9954e301026b798_variant_b::grounded_direct_v1
 * sample_id: codenet_a9954e301026b798_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int build_prime_neighborhood_score(const int *src, int rows, int cols, int max_factor, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || max_factor < 2) {
        return 0;
    }

    int limit = max_factor;
    if (limit > 4096) {
        limit = 4096;
    }

    int composite[4097];
    for (int i = 0; i <= 4096; ++i) {
        composite[i] = 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        dst[i] = 0;
    }

    int prime_count = 0;
    for (int p = 2; p <= limit; ++p) {
        if (composite[p]) {
            continue;
        }
        ++prime_count;

        for (int m = p + p; m <= limit; m += p) {
            composite[m] = 1;
        }

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                int v = src[idx];
                if (v < 0) {
                    v = -v;
                }
                if (v == 0 || (v % p) != 0) {
                    continue;
                }

                int acc = 0;
                int cnt = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        acc += src[nr * cols + nc];
                        ++cnt;
                    }
                }

                dst[idx] += acc / cnt;
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_neighborhood_score(const int *src, int rows, int cols, int max_factor, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || max_factor < 2) {
        return 0;
    }

    int limit = max_factor;
    if (limit > 4096) {
        limit = 4096;
    }

    int composite[4097];
    {
        size_t rem = 4097;
        int *pcomp = composite;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)pcomp, vz, vl);
            pcomp += vl;
            rem -= vl;
        }
    }

    int total = rows * cols;
    {
        size_t rem = (size_t)total;
        int *pdst = dst;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)pdst, vz, vl);
            pdst += vl;
            rem -= vl;
        }
    }

    int prime_count = 0;

    for (int p = 2; p <= limit; ++p) {
        if (composite[p]) {
            continue;
        }
        ++prime_count;

        for (int m = p + p; m <= limit; m += p) {
            composite[m] = 1;
        }

        for (int r = 0; r < rows; ++r) {
            if (r == 0 || r == rows - 1 || cols < 3) {
                for (int c = 0; c < cols; ++c) {
                    int idx = r * cols + c;
                    int v = src[idx];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v == 0 || (v % p) != 0) {
                        continue;
                    }

                    int acc = 0;
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            acc += src[nr * cols + nc];
                            ++cnt;
                        }
                    }
                    dst[idx] += acc / cnt;
                }
                continue;
            }

            {
                int c = 0;
                int idx = r * cols + c;
                int v = src[idx];
                if (v < 0) {
                    v = -v;
                }
                if (v != 0 && (v % p) == 0) {
                    int acc = 0;
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            acc += src[nr * cols + nc];
                            ++cnt;
                        }
                    }
                    dst[idx] += acc / cnt;
                }
            }

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                const int *up = src + (r - 1) * cols + (c - 1);
                const int *mid = src + r * cols + (c - 1);
                const int *dn = src + (r + 1) * cols + (c - 1);

                vint32m1_t up_l = __riscv_vle32_v_i32m1((const int32_t *)(up), vl);
                vint32m1_t up_m = __riscv_vle32_v_i32m1((const int32_t *)(up + 1), vl);
                vint32m1_t up_r = __riscv_vle32_v_i32m1((const int32_t *)(up + 2), vl);

                vint32m1_t md_l = __riscv_vle32_v_i32m1((const int32_t *)(mid), vl);
                vint32m1_t md_m = __riscv_vle32_v_i32m1((const int32_t *)(mid + 1), vl);
                vint32m1_t md_r = __riscv_vle32_v_i32m1((const int32_t *)(mid + 2), vl);

                vint32m1_t dn_l = __riscv_vle32_v_i32m1((const int32_t *)(dn), vl);
                vint32m1_t dn_m = __riscv_vle32_v_i32m1((const int32_t *)(dn + 1), vl);
                vint32m1_t dn_r = __riscv_vle32_v_i32m1((const int32_t *)(dn + 2), vl);

                vint32m1_t s0 = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
                s0 = __riscv_vadd_vv_i32m1(s0, up_r, vl);

                vint32m1_t s1 = __riscv_vadd_vv_i32m1(md_l, md_m, vl);
                s1 = __riscv_vadd_vv_i32m1(s1, md_r, vl);

                vint32m1_t s2 = __riscv_vadd_vv_i32m1(dn_l, dn_m, vl);
                s2 = __riscv_vadd_vv_i32m1(s2, dn_r, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s2, vl);

                vint32m1_t center = __riscv_vle32_v_i32m1((const int32_t *)(mid + 1), vl);
                int base = r * cols + c;
                vint32m1_t sign = __riscv_vsra_vx_i32m1(center, 31, vl);
                vint32m1_t vabs = __riscv_vxor_vv_i32m1(center, sign, vl);
                vabs = __riscv_vsub_vv_i32m1(vabs, sign, vl);
                vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vl);
                vuint32m1_t uabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs);
                vuint32m1_t rem = __riscv_vremu_vx_u32m1(uabs, (uint32_t)p, vl);
                vbool32_t mdiv = __riscv_vmseq_vx_u32m1_b32(rem, 0u, vl);
                vbool32_t mhit = __riscv_vmand_mm_b32(mnz, mdiv, vl);

                vint32m1_t add = __riscv_vdiv_vx_i32m1(sum, 9, vl);
                vint32m1_t add_m = __riscv_vmerge_vxm_i32m1(add, 0, mhit, vl);

                int *dstp = dst + base;
                vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)dstp, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vdst, add_m, vl);
                __riscv_vse32_v_i32m1((int32_t *)dstp, vout, vl);

                c += (int)vl;
            }

            {
                int c_right = cols - 1;
                int idx = r * cols + c_right;
                int v = src[idx];
                if (v < 0) {
                    v = -v;
                }
                if (v != 0 && (v % p) == 0) {
                    int acc = 0;
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c_right + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            acc += src[nr * cols + nc];
                            ++cnt;
                        }
                    }
                    dst[idx] += acc / cnt;
                }
            }
        }
    }

    return prime_count;
}
