/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3446
 * Dataset record id: teacher::codenet_82bc981df81d41f5_variant_b::grounded_direct_v1
 * sample_id: codenet_82bc981df81d41f5_variant_b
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
int count_prime_neighborhood_sums(const int *matrix, int rows, int cols, int stride, int start) {
    int count = 0;

    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    if (start < 2) {
        start = 2;
    }
    if ((start & 1) == 0 && start != 2) {
        start += 1;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += row_ptr[c + dc];
                }
            }

            if (sum < start) {
                continue;
            }
            if (sum == 2) {
                count++;
                continue;
            }
            if ((sum & 1) == 0) {
                continue;
            }

            int is_prime = 1;
            for (int d = 3; (long long)d * d <= (long long)sum; d += 2) {
                if (sum % d == 0) {
                    is_prime = 0;
                    break;
                }
            }

            if (is_prime) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prime_neighborhood_sums(const int *matrix, int rows, int cols, int stride, int start)
{
    int count = 0;

    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    if (start < 2) {
        start = 2;
    }
    if ((start & 1) == 0 && start != 2) {
        start += 1;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *row0 = (const int32_t *)(matrix + (r - 1) * stride);
        const int32_t *row1 = (const int32_t *)(matrix + r * stride);
        const int32_t *row2 = (const int32_t *)(matrix + (r + 1) * stride);

        const size_t len = (size_t)(cols - 2);
        size_t off = 0;

        vint32m1_t vcnt = vzero;

        for (; off + vlmax <= len; off += vlmax) {
            const int32_t *p0 = row0 + off;
            const int32_t *p1 = row1 + off;
            const int32_t *p2 = row2 + off;

            vint32m1_t a0 = __riscv_vle32_v_i32m1(p0, vlmax);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(p0 + 1, vlmax);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(p0 + 2, vlmax);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(p1, vlmax);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(p1 + 1, vlmax);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(p1 + 2, vlmax);

            vint32m1_t c0 = __riscv_vle32_v_i32m1(p2, vlmax);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(p2 + 1, vlmax);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(p2 + 2, vlmax);

            vint32m1_t s = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            s = __riscv_vadd_vv_i32m1(s, a2, vlmax);
            s = __riscv_vadd_vv_i32m1(s, b0, vlmax);
            s = __riscv_vadd_vv_i32m1(s, b1, vlmax);
            s = __riscv_vadd_vv_i32m1(s, b2, vlmax);
            s = __riscv_vadd_vv_i32m1(s, c0, vlmax);
            s = __riscv_vadd_vv_i32m1(s, c1, vlmax);
            s = __riscv_vadd_vv_i32m1(s, c2, vlmax);

            vbool32_t m_ge_start = __riscv_vmsge_vx_i32m1_b32(s, start, vlmax);
            vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(s, 2, vlmax);
            m_eq2 = __riscv_vmand_mm_b32(m_eq2, m_ge_start, vlmax);

            vuint32m1_t s_u = __riscv_vreinterpret_v_i32m1_u32m1(s);
            vuint32m1_t s_lsb = __riscv_vand_vx_u32m1(s_u, 1u, vlmax);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(s_lsb, 0u, vlmax);

            vbool32_t m_still = __riscv_vmand_mm_b32(m_ge_start, m_odd, vlmax);

            if (__riscv_vfirst_m_b32(m_still, vlmax) >= 0) {
                for (int d = 3; d < 46341; d += 2) {
                    long long dd64 = (long long)d * (long long)d;
                    if (dd64 > 2147483647LL) {
                        break;
                    }

                    vbool32_t m_active = __riscv_vmsge_vx_i32m1_b32(s, (int32_t)dd64, vlmax);
                    m_active = __riscv_vmand_mm_b32(m_active, m_still, vlmax);
                    if (__riscv_vfirst_m_b32(m_active, vlmax) < 0) {
                        break;
                    }

                    vint32m1_t rem = __riscv_vrem_vx_i32m1(s, d, vlmax);
                    vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vlmax);
                    m_div0 = __riscv_vmand_mm_b32(m_div0, m_active, vlmax);

                    if (__riscv_vfirst_m_b32(m_div0, vlmax) >= 0) {
                        m_still = __riscv_vmand_mm_b32(m_still, __riscv_vmnot_m_b32(m_div0, vlmax), vlmax);
                        if (__riscv_vfirst_m_b32(m_still, vlmax) < 0) {
                            break;
                        }
                    }
                }
            }

            vbool32_t m_prime = __riscv_vmor_mm_b32(m_eq2, m_still, vlmax);
            vcnt = __riscv_vadd_vv_i32m1_m(m_prime, vcnt, vones, vlmax);
        }

        const size_t tail = len - off;
        if (tail) {
            vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, tail, vlmax);

            const int32_t *p0 = row0 + off;
            const int32_t *p1 = row1 + off;
            const int32_t *p2 = row2 + off;

            vint32m1_t a0 = __riscv_vle32_v_i32m1_m(m_valid, p0, vlmax);
            vint32m1_t a1 = __riscv_vle32_v_i32m1_m(m_valid, p0 + 1, vlmax);
            vint32m1_t a2 = __riscv_vle32_v_i32m1_m(m_valid, p0 + 2, vlmax);

            vint32m1_t b0 = __riscv_vle32_v_i32m1_m(m_valid, p1, vlmax);
            vint32m1_t b1 = __riscv_vle32_v_i32m1_m(m_valid, p1 + 1, vlmax);
            vint32m1_t b2 = __riscv_vle32_v_i32m1_m(m_valid, p1 + 2, vlmax);

            vint32m1_t c0 = __riscv_vle32_v_i32m1_m(m_valid, p2, vlmax);
            vint32m1_t c1 = __riscv_vle32_v_i32m1_m(m_valid, p2 + 1, vlmax);
            vint32m1_t c2 = __riscv_vle32_v_i32m1_m(m_valid, p2 + 2, vlmax);

            vint32m1_t s = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            s = __riscv_vadd_vv_i32m1(s, a2, vlmax);
            s = __riscv_vadd_vv_i32m1(s, b0, vlmax);
            s = __riscv_vadd_vv_i32m1(s, b1, vlmax);
            s = __riscv_vadd_vv_i32m1(s, b2, vlmax);
            s = __riscv_vadd_vv_i32m1(s, c0, vlmax);
            s = __riscv_vadd_vv_i32m1(s, c1, vlmax);
            s = __riscv_vadd_vv_i32m1(s, c2, vlmax);

            vbool32_t m_ge_start = __riscv_vmsge_vx_i32m1_b32(s, start, vlmax);
            vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(s, 2, vlmax);
            m_eq2 = __riscv_vmand_mm_b32(m_eq2, m_ge_start, vlmax);

            vuint32m1_t s_u = __riscv_vreinterpret_v_i32m1_u32m1(s);
            vuint32m1_t s_lsb = __riscv_vand_vx_u32m1(s_u, 1u, vlmax);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(s_lsb, 0u, vlmax);

            vbool32_t m_still = __riscv_vmand_mm_b32(m_ge_start, m_odd, vlmax);
            m_still = __riscv_vmand_mm_b32(m_still, m_valid, vlmax);

            if (__riscv_vfirst_m_b32(m_still, vlmax) >= 0) {
                for (int d = 3; d < 46341; d += 2) {
                    long long dd64 = (long long)d * (long long)d;
                    if (dd64 > 2147483647LL) {
                        break;
                    }

                    vbool32_t m_active = __riscv_vmsge_vx_i32m1_b32(s, (int32_t)dd64, vlmax);
                    m_active = __riscv_vmand_mm_b32(m_active, m_still, vlmax);
                    if (__riscv_vfirst_m_b32(m_active, vlmax) < 0) {
                        break;
                    }

                    vint32m1_t rem = __riscv_vrem_vx_i32m1(s, d, vlmax);
                    vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vlmax);
                    m_div0 = __riscv_vmand_mm_b32(m_div0, m_active, vlmax);

                    if (__riscv_vfirst_m_b32(m_div0, vlmax) >= 0) {
                        m_still = __riscv_vmand_mm_b32(m_still, __riscv_vmnot_m_b32(m_div0, vlmax), vlmax);
                        if (__riscv_vfirst_m_b32(m_still, vlmax) < 0) {
                            break;
                        }
                    }
                }
            }

            vbool32_t m_prime = __riscv_vmor_mm_b32(m_eq2, m_still, vlmax);
            vcnt = __riscv_vadd_vv_i32m1_m(m_prime, vcnt, vones, vlmax);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
        int32_t row_count = 0;
        __riscv_vse32_v_i32m1(&row_count, vred, 1);
        count += (int)row_count;
    }

    return count;
}
