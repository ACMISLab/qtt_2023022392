/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4634
 * Dataset record id: teacher::codenet_b32fd2f445a2eb3c_variant_a::grounded_direct_v1
 * sample_id: codenet_b32fd2f445a2eb3c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int score_strided_quad_sums(const int *arr, int n, int stride, int target, int *lane_scores, int lane_count) {
    int total_score = 0;

    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int lane = 0; lane < stride && lane < n; ++lane) {
        int lane_score = 0;
        const int *lane_ptr = arr + lane;
        int lane_len = (n - lane + stride - 1) / stride;

        for (int i = 0; i < lane_len; ++i) {
            int sum_i = lane_ptr[i * stride];
            for (int j = i + 1; j < lane_len; ++j) {
                int sum_ij = sum_i + lane_ptr[j * stride];
                for (int k = j + 1; k < lane_len; ++k) {
                    int sum_ijk = sum_ij + lane_ptr[k * stride];
                    for (int t = k + 1; t < lane_len; ++t) {
                        int s = sum_ijk + lane_ptr[t * stride];
                        if (s == target) {
                            lane_score += 2;
                        } else if (s < target) {
                            lane_score += 1;
                        } else {
                            lane_score -= 1;
                        }
                    }
                }
            }
        }

        if (lane_scores && lane < lane_count) {
            lane_scores[lane] += lane_score;
        }
        total_score += lane_score;
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_quad_sums(const int *arr, int n, int stride, int target, int *lane_scores, int lane_count)
{
    int total_score = 0;

    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int lane = 0; lane < stride && lane < n; ++lane) {
        int lane_score = 0;
        const int *lane_ptr = arr + lane;
        int lane_len = (n - lane + stride - 1) / stride;

        for (int i = 0; i < lane_len; ++i) {
            int sum_i = lane_ptr[i * stride];
            for (int j = i + 1; j < lane_len; ++j) {
                int sum_ij = sum_i + lane_ptr[j * stride];
                for (int k = j + 1; k < lane_len; ++k) {
                    int sum_ijk = sum_ij + lane_ptr[k * stride];
                    int t = k + 1;

                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                    for (; t + (int)vlmax <= lane_len; t += (int)vlmax) {
                        vint32m1_t vt = __riscv_vlse32_v_i32m1(lane_ptr + t * stride, byte_stride, vlmax);
                        vint32m1_t vs = __riscv_vadd_vx_i32m1(vt, sum_ijk, vlmax);

                        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, target, vlmax);
                        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vs, target, vlmax);

                        vint32m1_t vscore = __riscv_vmv_v_x_i32m1(-1, vlmax);
                        vscore = __riscv_vmerge_vxm_i32m1(vscore, 1, m_lt, vlmax);
                        vscore = __riscv_vmerge_vxm_i32m1(vscore, 2, m_eq, vlmax);

                        vacc = __riscv_vadd_vv_i32m1(vacc, vscore, vlmax);
                    }

                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero32, vlmax);
                    lane_score += __riscv_vmv_x_s_i32m1_i32(vred);

                    for (; t < lane_len; ++t) {
                        int s = sum_ijk + lane_ptr[t * stride];
                        if (s == target) {
                            lane_score += 2;
                        } else if (s < target) {
                            lane_score += 1;
                        } else {
                            lane_score -= 1;
                        }
                    }
                }
            }
        }

        if (lane_scores && lane < lane_count) {
            lane_scores[lane] += lane_score;
        }
        total_score += lane_score;
    }

    return total_score;
}
