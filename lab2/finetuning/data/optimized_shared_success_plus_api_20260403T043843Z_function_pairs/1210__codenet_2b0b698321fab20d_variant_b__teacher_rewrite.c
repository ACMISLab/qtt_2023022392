/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1210
 * Dataset record id: teacher::codenet_2b0b698321fab20d_variant_b::grounded_direct_v1
 * sample_id: codenet_2b0b698321fab20d_variant_b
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
int blocked_neighbor_phi_mix(const int *src, int rows, int cols, int stride, int block_rows, int block_cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0) {
        return -1;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * stride + c;
                    long long abs_v = src[idx];
                    if (abs_v < 0) {
                        abs_v = -abs_v;
                    }

                    unsigned int rem = (unsigned int)abs_v;
                    unsigned int phi = rem;

                    if (rem > 1U) {
                        unsigned int p = 2U;
                        while ((unsigned long long)p * (unsigned long long)p <= (unsigned long long)rem) {
                            if (rem % p == 0U) {
                                while (rem % p == 0U) {
                                    rem /= p;
                                }
                                phi -= phi / p;
                            }
                            ++p;
                        }
                        if (rem > 1U) {
                            phi -= phi / rem;
                        }
                    } else {
                        phi = rem;
                    }

                    int neighbor_sum = src[idx];
                    if (r > 0) {
                        neighbor_sum += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < rows) {
                        neighbor_sum += src[(r + 1) * stride + c];
                    }
                    if (c > 0) {
                        neighbor_sum += src[r * stride + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        neighbor_sum += src[r * stride + (c + 1)];
                    }

                    dst[idx] = neighbor_sum + (int)phi;
                    ++c;
                }
                ++r;
            }

            bc += block_cols;
        }

        br += block_rows;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighbor_phi_mix(const int *src, int rows, int cols, int stride, int block_rows, int block_cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_rows <= 0 || block_cols <= 0) {
        return -1;
    }

    size_t span_elems = (size_t)rows * (size_t)stride;
    uintptr_t src_begin = (uintptr_t)(const void *)src;
    uintptr_t src_end = src_begin + span_elems * sizeof(int);
    uintptr_t dst_begin = (uintptr_t)(void *)dst;
    uintptr_t dst_end = dst_begin + span_elems * sizeof(int);
    int no_overlap = (dst_end <= src_begin) || (src_end <= dst_begin);
    int use_vector = no_overlap && cols >= 3;

    int br = 0;
    while (br < rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int base = r * stride;
                const int *row_ptr = src + base;
                const int *top_ptr = (r > 0) ? (src + (r - 1) * stride) : (const int *)0;
                const int *bot_ptr = (r + 1 < rows) ? (src + (r + 1) * stride) : (const int *)0;
                int *dst_row = dst + base;

                int c = bc;
                int interior_begin = bc;
                if (interior_begin < 1) {
                    interior_begin = 1;
                }
                if (interior_begin > c_end) {
                    interior_begin = c_end;
                }

                while (c < interior_begin) {
                    int idx = base + c;
                    long long abs_v = src[idx];
                    if (abs_v < 0) {
                        abs_v = -abs_v;
                    }

                    unsigned int rem = (unsigned int)abs_v;
                    unsigned int phi = rem;

                    if (rem > 1U) {
                        unsigned int p = 2U;
                        while ((unsigned long long)p * (unsigned long long)p <= (unsigned long long)rem) {
                            if (rem % p == 0U) {
                                while (rem % p == 0U) {
                                    rem /= p;
                                }
                                phi -= phi / p;
                            }
                            ++p;
                        }
                        if (rem > 1U) {
                            phi -= phi / rem;
                        }
                    } else {
                        phi = rem;
                    }

                    int neighbor_sum = src[idx];
                    if (r > 0) {
                        neighbor_sum += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < rows) {
                        neighbor_sum += src[(r + 1) * stride + c];
                    }
                    if (c > 0) {
                        neighbor_sum += src[base + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        neighbor_sum += src[base + (c + 1)];
                    }

                    dst[idx] = neighbor_sum + (int)phi;
                    ++c;
                }

                int interior_end = c_end;
                if (interior_end > cols - 1) {
                    interior_end = cols - 1;
                }

                if (use_vector && c < interior_end) {
                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);

                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
                        vint32m1_t vneg = __riscv_vneg_v_i32m1(vcenter, vl);
                        vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vcenter, vneg, mneg, vl);
                        vuint32m1_t rem = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);
                        vuint32m1_t phi = rem;
                        vbool32_t m_gt1 = __riscv_vmsgtu_vx_u32m1_b32(rem, 1u, vl);

                        for (uint32_t d = 2u;; ++d) {
                            uint64_t dsq64 = (uint64_t)d * (uint64_t)d;
                            if (dsq64 > 0xFFFFFFFFull) {
                                break;
                            }

                            uint32_t dsq = (uint32_t)dsq64;
                            vbool32_t m_cont = __riscv_vmsgeu_vx_u32m1_b32(rem, dsq, vl);
                            m_cont = __riscv_vmand_mm_b32(m_cont, m_gt1, vl);
                            if (__riscv_vcpop_m_b32(m_cont, vl) == 0) {
                                break;
                            }

                            vuint32m1_t vmod = __riscv_vremu_vx_u32m1(rem, d, vl);
                            vbool32_t m_div = __riscv_vmseq_vx_u32m1_b32(vmod, 0u, vl);
                            m_div = __riscv_vmand_mm_b32(m_div, m_cont, vl);

                            if (__riscv_vcpop_m_b32(m_div, vl) != 0) {
                                vuint32m1_t phi_div = __riscv_vdivu_vx_u32m1(phi, d, vl);
                                vuint32m1_t phi_sub = __riscv_vsub_vv_u32m1(phi, phi_div, vl);
                                phi = __riscv_vmerge_vvm_u32m1(phi, phi_sub, m_div, vl);

                                for (;;) {
                                    vuint32m1_t vmod2 = __riscv_vremu_vx_u32m1(rem, d, vl);
                                    vbool32_t m_more = __riscv_vmseq_vx_u32m1_b32(vmod2, 0u, vl);
                                    m_more = __riscv_vmand_mm_b32(m_more, m_div, vl);
                                    if (__riscv_vcpop_m_b32(m_more, vl) == 0) {
                                        break;
                                    }
                                    vuint32m1_t rem_div = __riscv_vdivu_vx_u32m1(rem, d, vl);
                                    rem = __riscv_vmerge_vvm_u32m1(rem, rem_div, m_more, vl);
                                }
                            }
                        }

                        vbool32_t m_rem = __riscv_vmsgtu_vx_u32m1_b32(rem, 1u, vl);
                        if (__riscv_vcpop_m_b32(m_rem, vl) != 0) {
                            vuint32m1_t rem_safe = __riscv_vmerge_vxm_u32m1(
                                rem, 1u, __riscv_vmnot_m_b32(m_rem, vl), vl);
                            vuint32m1_t phi_div = __riscv_vdivu_vv_u32m1(phi, rem_safe, vl);
                            vuint32m1_t phi_sub = __riscv_vsub_vv_u32m1(phi, phi_div, vl);
                            phi = __riscv_vmerge_vvm_u32m1(phi, phi_sub, m_rem, vl);
                        }

                        vint32m1_t vphi = __riscv_vreinterpret_v_u32m1_i32m1(phi);

                        vint32m1_t vacc = vcenter;
                        if (top_ptr) {
                            vint32m1_t vtop = __riscv_vle32_v_i32m1((const int32_t *)(top_ptr + c), vl);
                            vacc = __riscv_vadd_vv_i32m1(vacc, vtop, vl);
                        }
                        if (bot_ptr) {
                            vint32m1_t vbot = __riscv_vle32_v_i32m1((const int32_t *)(bot_ptr + c), vl);
                            vacc = __riscv_vadd_vv_i32m1(vacc, vbot, vl);
                        }
                        vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c - 1), vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c + 1), vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);

                        vint32m1_t vout = __riscv_vadd_vv_i32m1(vacc, vphi, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vout, vl);

                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    int idx = base + c;
                    long long abs_v = src[idx];
                    if (abs_v < 0) {
                        abs_v = -abs_v;
                    }

                    unsigned int rem = (unsigned int)abs_v;
                    unsigned int phi = rem;

                    if (rem > 1U) {
                        unsigned int p = 2U;
                        while ((unsigned long long)p * (unsigned long long)p <= (unsigned long long)rem) {
                            if (rem % p == 0U) {
                                while (rem % p == 0U) {
                                    rem /= p;
                                }
                                phi -= phi / p;
                            }
                            ++p;
                        }
                        if (rem > 1U) {
                            phi -= phi / rem;
                        }
                    } else {
                        phi = rem;
                    }

                    int neighbor_sum = src[idx];
                    if (r > 0) {
                        neighbor_sum += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < rows) {
                        neighbor_sum += src[(r + 1) * stride + c];
                    }
                    if (c > 0) {
                        neighbor_sum += src[base + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        neighbor_sum += src[base + (c + 1)];
                    }

                    dst[idx] = neighbor_sum + (int)phi;
                    ++c;
                }

                ++r;
            }

            bc += block_cols;
        }

        br += block_rows;
    }

    return 0;
}
