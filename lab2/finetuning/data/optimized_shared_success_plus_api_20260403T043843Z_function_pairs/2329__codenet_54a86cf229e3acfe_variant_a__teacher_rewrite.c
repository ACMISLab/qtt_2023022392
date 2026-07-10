/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2329
 * Dataset record id: teacher::codenet_54a86cf229e3acfe_variant_a::grounded_direct_v1
 * sample_id: codenet_54a86cf229e3acfe_variant_a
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
long long count_descending_strided_sums(const int *limits, int n, int stride, int target, int max_value, long long *state, long long *scratch) {
    if (n <= 0 || stride <= 0 || target < 0 || max_value <= 0 || limits == 0 || state == 0 || scratch == 0) {
        return 0;
    }

    int width = max_value + 1;
    int cells = (target + 1) * width;
    for (int i = 0; i < cells; ++i) {
        state[i] = 0;
    }

    int first_cap = limits[0];
    if (first_cap > max_value) {
        first_cap = max_value;
    }
    for (int v = 1; v <= first_cap && v <= target; ++v) {
        state[v * width + v] = 1;
    }

    for (int pos = 1; pos < n; ++pos) {
        for (int i = 0; i < cells; ++i) {
            scratch[i] = 0;
        }

        int cap = limits[pos * stride];
        if (cap > max_value) {
            cap = max_value;
        }
        if (cap <= 0) {
            for (int i = 0; i < cells; ++i) {
                state[i] = 0;
            }
            continue;
        }

        for (int sum = 1; sum <= target; ++sum) {
            long long *row = state + sum * width;
            for (int last = 1; last <= max_value; ++last) {
                long long ways = row[last];
                if (ways == 0) {
                    continue;
                }

                int upper = cap;
                if (last - 1 < upper) {
                    upper = last - 1;
                }

                for (int v = 1; v <= upper; ++v) {
                    int next_sum = sum + v;
                    if (next_sum > target) {
                        break;
                    }
                    scratch[next_sum * width + v] += ways;
                }
            }
        }

        for (int i = 0; i < cells; ++i) {
            state[i] = scratch[i];
        }
    }

    long long total = 0;
    long long *target_row = state + target * width;
    for (int last = 1; last <= max_value; ++last) {
        total += target_row[last];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_descending_strided_sums(const int *limits, int n, int stride, int target, int max_value, long long *state, long long *scratch)
{
    if (n <= 0 || stride <= 0 || target < 0 || max_value <= 0 || limits == 0 || state == 0 || scratch == 0) {
        return 0;
    }

    int width = max_value + 1;
    int cells = (target + 1) * width;

    {
        int i = 0;
        while (i < cells) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cells - i));
            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(state + i), z, vl);
            i += (int)vl;
        }
    }

    int first_cap = limits[0];
    if (first_cap > max_value) {
        first_cap = max_value;
    }
    for (int v = 1; v <= first_cap && v <= target; ++v) {
        state[v * width + v] = 1;
    }

    ptrdiff_t diag_stride_bytes = (ptrdiff_t)(width + 1) * (ptrdiff_t)sizeof(long long);

    for (int pos = 1; pos < n; ++pos) {
        {
            int i = 0;
            while (i < cells) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cells - i));
                vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(scratch + i), z, vl);
                i += (int)vl;
            }
        }

        int cap = limits[pos * stride];
        if (cap > max_value) {
            cap = max_value;
        }
        if (cap <= 0) {
            int i = 0;
            while (i < cells) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cells - i));
                vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(state + i), z, vl);
                i += (int)vl;
            }
            continue;
        }

        for (int sum = 1; sum <= target; ++sum) {
            long long *row = state + sum * width;
            int remain = target - sum;
            if (remain <= 0) {
                continue;
            }

            for (int last = 1; last <= max_value; ++last) {
                long long ways = row[last];
                if (ways == 0) {
                    continue;
                }

                int upper = cap;
                if (last - 1 < upper) {
                    upper = last - 1;
                }
                if (remain < upper) {
                    upper = remain;
                }
                if (upper <= 0) {
                    continue;
                }

                int v = 1;
                while (v <= upper) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(upper - v + 1));
                    long long *dst = scratch + sum * width + v * (width + 1);

                    vint64m1_t oldv = __riscv_vlse64_v_i64m1((const int64_t *)dst, diag_stride_bytes, vl);
                    vint64m1_t addv = __riscv_vmv_v_x_i64m1((int64_t)ways, vl);
                    vint64m1_t newv = __riscv_vadd_vv_i64m1(oldv, addv, vl);
                    __riscv_vsse64_v_i64m1((int64_t *)dst, diag_stride_bytes, newv, vl);

                    v += (int)vl;
                }
            }
        }

        {
            int i = 0;
            while (i < cells) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cells - i));
                vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(scratch + i), vl);
                __riscv_vse64_v_i64m1((int64_t *)(state + i), v, vl);
                i += (int)vl;
            }
        }
    }

    long long *target_row = state + target * width;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int last = 1;
    while (last <= max_value) {
        size_t remaining = (size_t)(max_value - last + 1);
        size_t chunk = remaining < vlmax ? remaining : vlmax;
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)chunk, vlmax);
        vint64m1_t v = __riscv_vle64_v_i64m1_m(m, (const int64_t *)(target_row + last), vlmax);
        vacc = __riscv_vadd_vv_i64m1_m(m, vacc, v, vlmax);
        last += (int)chunk;
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vinit, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
