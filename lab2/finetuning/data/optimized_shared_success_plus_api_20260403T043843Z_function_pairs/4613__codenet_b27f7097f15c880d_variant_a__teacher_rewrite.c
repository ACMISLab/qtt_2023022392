/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4613
 * Dataset record id: teacher::codenet_b27f7097f15c880d_variant_a::grounded_direct_v1
 * sample_id: codenet_b27f7097f15c880d_variant_a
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
int summarize_strided_combination_counts(const int *data, int n, int stride, int max_pick, int max_sum, long long *dp, int *scores) {
    if (!data || !dp || !scores || n <= 0 || stride <= 0 || max_pick <= 0 || max_sum < 0) {
        return -1;
    }

    int width = max_sum + 1;
    for (int pick = 0; pick <= max_pick; ++pick) {
        long long *row = dp + pick * width;
        for (int sum = 0; sum <= max_sum; ++sum) {
            row[sum] = 0;
        }
    }
    dp[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int v = data[i];
        if (v < 0) {
            v = -v;
        }
        if (v > max_sum) {
            continue;
        }

        for (int pick = max_pick; pick >= 1; --pick) {
            long long *curr = dp + pick * width;
            long long *prev = dp + (pick - 1) * width;
            for (int sum = max_sum; sum >= v; --sum) {
                long long base = prev[sum - v];
                if (base == 0) {
                    continue;
                }
                if ((sum & 1) == 0) {
                    curr[sum] += base;
                } else {
                    curr[sum] += (base > 1) ? (base - 1) : 1;
                }
            }
        }
    }

    int nonzero_states = 0;
    for (int pick = 1; pick <= max_pick; ++pick) {
        long long reduced = 0;
        long long *row = dp + pick * width;
        for (int sum = 0; sum <= max_sum; ++sum) {
            long long cnt = row[sum];
            if (cnt == 0) {
                continue;
            }
            reduced += (sum % 3 == 0) ? cnt : (cnt + 1) / 2;
            ++nonzero_states;
        }

        if (reduced > 2147483647LL) {
            scores[pick - 1] = 2147483647;
        } else {
            scores[pick - 1] = (int)reduced;
        }
    }

    return nonzero_states;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_combination_counts(const int *data, int n, int stride, int max_pick, int max_sum, long long *dp, int *scores)
{
    if (!data || !dp || !scores || n <= 0 || stride <= 0 || max_pick <= 0 || max_sum < 0) {
        return -1;
    }

    int width = max_sum + 1;
    for (int pick = 0; pick <= max_pick; ++pick) {
        int64_t *row = (int64_t *)(dp + (ptrdiff_t)pick * width);
        int sum = 0;
        while (sum < width) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(width - sum));
            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(row + sum, z, vl);
            sum += (int)vl;
        }
    }
    dp[0] = 1;

    const ptrdiff_t lane2_bytes = (ptrdiff_t)(2 * (int)sizeof(int64_t));

    for (int i = 0; i < n; i += stride) {
        int v = data[i];
        if (v < 0) {
            v = -v;
        }
        if (v > max_sum) {
            continue;
        }

        for (int pick = max_pick; pick >= 1; --pick) {
            int64_t *curr = (int64_t *)(dp + (ptrdiff_t)pick * width);
            int64_t *prev = (int64_t *)(dp + (ptrdiff_t)(pick - 1) * width);

            int even_start = (v & 1) ? (v + 1) : v;
            if (even_start <= max_sum) {
                int even_cnt = ((max_sum - even_start) >> 1) + 1;
                int done = 0;
                while (done < even_cnt) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(even_cnt - done));
                    int64_t *curr_ptr = curr + even_start + (done << 1);
                    int64_t *prev_ptr = prev + (even_start - v) + (done << 1);
                    vint64m1_t vc = __riscv_vlse64_v_i64m1(curr_ptr, lane2_bytes, vl);
                    vint64m1_t vb = __riscv_vlse64_v_i64m1(prev_ptr, lane2_bytes, vl);
                    vint64m1_t vu = __riscv_vadd_vv_i64m1(vc, vb, vl);
                    __riscv_vsse64_v_i64m1(curr_ptr, lane2_bytes, vu, vl);
                    done += (int)vl;
                }
            }

            int odd_start = (v & 1) ? v : (v + 1);
            if (odd_start <= max_sum) {
                int odd_cnt = ((max_sum - odd_start) >> 1) + 1;
                int done = 0;
                while (done < odd_cnt) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(odd_cnt - done));
                    int64_t *curr_ptr = curr + odd_start + (done << 1);
                    int64_t *prev_ptr = prev + (odd_start - v) + (done << 1);

                    vint64m1_t vc = __riscv_vlse64_v_i64m1(curr_ptr, lane2_bytes, vl);
                    vint64m1_t vb = __riscv_vlse64_v_i64m1(prev_ptr, lane2_bytes, vl);

                    vbool64_t m_gt1 = __riscv_vmsgt_vx_i64m1_b64(vb, 1, vl);
                    vint64m1_t vb_minus1 = __riscv_vsub_vx_i64m1(vb, 1, vl);
                    vint64m1_t addend = __riscv_vmerge_vxm_i64m1(vb_minus1, 1, m_gt1, vl);
                    vbool64_t m_nz = __riscv_vmsne_vx_i64m1_b64(vb, 0, vl);
                    addend = __riscv_vmerge_vxm_i64m1(addend, 0, m_nz, vl);

                    vint64m1_t vo = __riscv_vadd_vv_i64m1(vc, addend, vl);
                    __riscv_vsse64_v_i64m1(curr_ptr, lane2_bytes, vo, vl);
                    done += (int)vl;
                }
            }
        }
    }

    int nonzero_states = 0;
    for (int pick = 1; pick <= max_pick; ++pick) {
        long long reduced = 0;
        long long *row = dp + (ptrdiff_t)pick * width;
        for (int sum = 0; sum <= max_sum; ++sum) {
            long long cnt = row[sum];
            if (cnt == 0) {
                continue;
            }
            reduced += (sum % 3 == 0) ? cnt : (cnt + 1) / 2;
            ++nonzero_states;
        }

        if (reduced > 2147483647LL) {
            scores[pick - 1] = 2147483647;
        } else {
            scores[pick - 1] = (int)reduced;
        }
    }

    return nonzero_states;
}
