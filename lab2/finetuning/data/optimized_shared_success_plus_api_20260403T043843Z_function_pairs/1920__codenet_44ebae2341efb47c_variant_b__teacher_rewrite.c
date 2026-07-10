/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1920
 * Dataset record id: teacher::codenet_44ebae2341efb47c_variant_b::grounded_direct_v1
 * sample_id: codenet_44ebae2341efb47c_variant_b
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
void matrix_prime_neighborhood_score(const int *src, int rows, int cols, int src_stride,
                                     int max_check, int *dst, int dst_stride)
{
    if (rows <= 0 || cols <= 0 || src_stride <= 0 || dst_stride <= 0) {
        return;
    }

    if (max_check < 2) {
        max_check = 2;
    }
    if (max_check > 4096) {
        max_check = 4096;
    }

    unsigned char is_prime[4097];
    for (int i = 0; i <= max_check; ++i) {
        is_prime[i] = 1u;
    }
    is_prime[0] = 0u;
    is_prime[1] = 0u;

    for (int p = 2; p * p <= max_check; ++p) {
        if (is_prime[p]) {
            for (int m = p * p; m <= max_check; m += p) {
                is_prime[m] = 0u;
            }
        }
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int composite_neighbors = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            int v = src[rr * src_stride + cc];
                            if (v < 0) {
                                v = -v;
                            }

                            if (v > 1) {
                                int is_composite = 0;
                                if (v <= max_check) {
                                    is_composite = !is_prime[v];
                                } else {
                                    for (int p = 2; p <= max_check && p * p <= v; ++p) {
                                        if (is_prime[p] && (v % p == 0)) {
                                            is_composite = 1;
                                            break;
                                        }
                                    }
                                }
                                composite_neighbors += is_composite;
                            }
                        }
                    }

                    dst[r * dst_stride + c] = composite_neighbors;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_prime_neighborhood_score(const int *src, int rows, int cols, int src_stride, int max_check, int *dst, int dst_stride)
{
    if (rows <= 0 || cols <= 0 || src_stride <= 0 || dst_stride <= 0) {
        return;
    }

    if (max_check < 2) {
        max_check = 2;
    }
    if (max_check > 4096) {
        max_check = 4096;
    }

    unsigned char is_prime[4097];
    for (int i = 0; i <= max_check; ++i) {
        is_prime[i] = 1u;
    }
    is_prime[0] = 0u;
    is_prime[1] = 0u;

    for (int p = 2; p * p <= max_check; ++p) {
        if (is_prime[p]) {
            for (int m = p * p; m <= max_check; m += p) {
                is_prime[m] = 0u;
            }
        }
    }

    int primes[4097];
    int prime_count = 0;
    for (int p = 2; p <= max_check; ++p) {
        if (is_prime[p]) {
            primes[prime_count++] = p;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *dst_row = dst + r * dst_stride;

        {
            int c = 0;
            int composite_neighbors = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[rr * src_stride + cc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v > 1) {
                        int is_composite = 0;
                        if (v <= max_check) {
                            is_composite = !is_prime[v];
                        } else {
                            for (int p = 2; p <= max_check && p * p <= v; ++p) {
                                if (is_prime[p] && (v % p == 0)) {
                                    is_composite = 1;
                                    break;
                                }
                            }
                        }
                        composite_neighbors += is_composite;
                    }
                }
            }
            dst_row[c] = composite_neighbors;
        }

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    const unsigned int *src_row_u =
                        (const unsigned int *)(src + (ptrdiff_t)rr * (ptrdiff_t)src_stride + (ptrdiff_t)c);

                    vuint32m1_t vraw = __riscv_vle32_v_u32m1(src_row_u, vl);
                    vbool32_t m_neg = __riscv_vmsgtu_vx_u32m1_b32(vraw, 2147483647u, vl);
                    vuint32m1_t vneg = __riscv_vrsub_vx_u32m1(vraw, 0u, vl);
                    vuint32m1_t vabs = __riscv_vmerge_vvm_u32m1(vraw, vneg, m_neg, vl);

                    vbool32_t m_gt1 = __riscv_vmsgtu_vx_u32m1_b32(vabs, 1u, vl);
                    vbool32_t m_comp = __riscv_vmsne_vx_u32m1_b32(__riscv_vmv_v_x_u32m1(0u, vl), 0u, vl);

                    for (int pi = 0; pi < prime_count; ++pi) {
                        const uint32_t p = (uint32_t)primes[pi];
                        const uint32_t pp = p * p;

                        vbool32_t m_ge = __riscv_vmsgtu_vx_u32m1_b32(vabs, pp - 1u, vl);
                        vbool32_t m_need = __riscv_vmand_mm_b32(m_gt1, m_ge, vl);
                        m_need = __riscv_vmand_mm_b32(m_need, __riscv_vmnot_m_b32(m_comp, vl), vl);
                        if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                            break;
                        }

                        vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vabs, p, vl);
                        vbool32_t m_div0 = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
                        vbool32_t m_hit = __riscv_vmand_mm_b32(m_need, m_div0, vl);
                        m_comp = __riscv_vmor_mm_b32(m_comp, m_hit, vl);
                    }

                    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    const vint32m1_t v_mid = __riscv_vmerge_vxm_i32m1(vzero, 1, m_comp, vl);

                    ptrdiff_t base = (ptrdiff_t)rr * (ptrdiff_t)src_stride + (ptrdiff_t)c;
                    int halo_v[2];
                    halo_v[0] = src[base - 1];
                    halo_v[1] = src[base + (ptrdiff_t)vl];

                    int halo_comp[2];
                    for (int h = 0; h < 2; ++h) {
                        int v = halo_v[h];
                        if (v < 0) {
                            v = -v;
                        }
                        int is_comp = 0;
                        if (v > 1) {
                            if (v <= max_check) {
                                is_comp = !is_prime[v];
                            } else {
                                for (int pi = 0; pi < prime_count; ++pi) {
                                    int p = primes[pi];
                                    if (p * p > v) {
                                        break;
                                    }
                                    if (v % p == 0) {
                                        is_comp = 1;
                                        break;
                                    }
                                }
                            }
                        }
                        halo_comp[h] = is_comp;
                    }

                    vint32m1_t v_left = __riscv_vslide1up_vx_i32m1(v_mid, halo_comp[0], vl);
                    vint32m1_t v_right = __riscv_vslide1down_vx_i32m1(v_mid, halo_comp[1], vl);

                    vacc = __riscv_vadd_vv_i32m1(vacc, v_left, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v_mid, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v_right, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vacc, vl);
                c += (int)vl;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int composite_neighbors = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[rr * src_stride + cc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v > 1) {
                        int is_composite = 0;
                        if (v <= max_check) {
                            is_composite = !is_prime[v];
                        } else {
                            for (int p = 2; p <= max_check && p * p <= v; ++p) {
                                if (is_prime[p] && (v % p == 0)) {
                                    is_composite = 1;
                                    break;
                                }
                            }
                        }
                        composite_neighbors += is_composite;
                    }
                }
            }
            dst_row[c] = composite_neighbors;
        }
    }
}
