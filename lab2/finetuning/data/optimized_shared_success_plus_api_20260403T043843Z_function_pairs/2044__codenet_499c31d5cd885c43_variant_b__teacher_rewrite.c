/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2044
 * Dataset record id: teacher::codenet_499c31d5cd885c43_variant_b::grounded_direct_v1
 * sample_id: codenet_499c31d5cd885c43_variant_b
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
void prime_neighborhood_average_blocked(const int *matrix, int rows, int cols, int *out)
{
    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int count = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            int v = matrix[nr * cols + nc];
                            int is_prime = 0;

                            if (v == 2) {
                                is_prime = 1;
                            } else if (v > 2 && (v & 1)) {
                                is_prime = 1;
                                for (int d = 3; d <= v / d; d += 2) {
                                    if (v % d == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }

                            if (is_prime) {
                                sum += v;
                                ++count;
                            }
                        }
                    }

                    out[r * cols + c] = (count > 0) ? (sum / count) : 0;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_average_blocked(const int *matrix, int rows, int cols, int *out)
{
    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int left = c - 1;
                    if (left < 0) {
                        left = 0;
                    }
                    int right = c + 1;
                    if (right >= cols) {
                        right = cols - 1;
                    }

                    int span = right - left + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)span);
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        const int32_t *base = (const int32_t *)(matrix + nr * cols + left);
                        vint32m1_t vvals = __riscv_vle32_v_i32m1(base, vl);

                        vbool32_t m_prime = __riscv_vmseq_vx_i32m1_b32(vvals, 2, vl);
                        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vvals, 2, vl);
                        vint32m1_t vodd = __riscv_vand_vx_i32m1(vvals, 1, vl);
                        vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(vodd, 1, vl);
                        vbool32_t still_prime = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);

                        for (int d = 3;; d += 2) {
                            long long d2_ll = (long long)d * (long long)d;
                            if (d2_ll > 0x7fffffffLL) {
                                break;
                            }
                            int d2 = (int)d2_ll;

                            vbool32_t m_lt_d2 = __riscv_vmslt_vx_i32m1_b32(vvals, d2, vl);
                            vbool32_t m_ge_d2 = __riscv_vmnot_m_b32(m_lt_d2, vl);
                            vbool32_t m_need = __riscv_vmand_mm_b32(still_prime, m_ge_d2, vl);
                            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                                break;
                            }

                            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vvals, d, vl);
                            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                            vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div, vl);
                            vbool32_t m_not_comp = __riscv_vmnot_m_b32(m_comp, vl);
                            still_prime = __riscv_vmand_mm_b32(still_prime, m_not_comp, vl);

                            if (__riscv_vcpop_m_b32(still_prime, vl) == 0) {
                                break;
                            }
                        }

                        m_prime = __riscv_vmor_mm_b32(m_prime, still_prime, vl);
                        vsum = __riscv_vadd_vv_i32m1_m(m_prime, vsum, vvals, vl);
                        vcount = __riscv_vadd_vx_i32m1_m(m_prime, vcount, 1, vl);
                    }

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
                    vint32m1_t vc = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vl);
                    int sum = __riscv_vmv_x_s_i32m1_i32(vs);
                    int count = __riscv_vmv_x_s_i32m1_i32(vc);

                    out[r * cols + c] = (count > 0) ? (sum / count) : 0;
                }
            }
        }
    }
}
