/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1147
 * Dataset record id: teacher::codenet_28b0198006f5cfc0_variant_a::grounded_direct_v1
 * sample_id: codenet_28b0198006f5cfc0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int repair_strided_sequence(int *values, int n, int stride, int max_value, int missing_value, int *used_all, int *used_by_lane) {
    if (!values || !used_all || !used_by_lane || n <= 0 || stride <= 0 || max_value <= 0) {
        return -1;
    }

    int width = max_value + 1;
    for (int v = 0; v <= max_value; ++v) {
        used_all[v] = 0;
    }
    for (int lane = 0; lane < stride; ++lane) {
        int *lane_set = used_by_lane + lane * width;
        for (int v = 0; v <= max_value; ++v) {
            lane_set[v] = 0;
        }
    }

    int conflicts = 0;
    for (int i = 0; i < n; ++i) {
        int v = values[i];
        if (v == missing_value) {
            continue;
        }
        if (v < 1 || v > max_value) {
            return -2;
        }

        int lane = i % stride;
        int *lane_set = used_by_lane + lane * width;
        if (used_all[v] || lane_set[v]) {
            values[i] = missing_value;
            ++conflicts;
            continue;
        }

        used_all[v] = 1;
        lane_set[v] = 1;
    }

    int filled = 0;
    for (int i = 0; i < n; ++i) {
        if (values[i] != missing_value) {
            continue;
        }

        int lane = i % stride;
        int *lane_set = used_by_lane + lane * width;
        int chosen = 0;

        for (int v = 1; v <= max_value; ++v) {
            if (!used_all[v] && !lane_set[v]) {
                chosen = v;
                break;
            }
        }

        if (chosen == 0) {
            for (int v = 1; v <= max_value; ++v) {
                if (!lane_set[v]) {
                    chosen = v;
                    break;
                }
            }
        }

        if (chosen == 0) {
            return -3;
        }

        values[i] = chosen;
        used_all[chosen] = 1;
        lane_set[chosen] = 1;
        ++filled;
    }

    long long score = 0;
    for (int lane = 0; lane < stride; ++lane) {
        long long lane_sum = 0;
        int step = 0;

        for (int i = lane; i < n; i += stride) {
            int v = values[i];

            if ((step & 1) == 0) {
                lane_sum += v;
            } else {
                lane_sum -= v;
            }

            if ((v & 1) == 0) {
                values[i] = v / 2;
            } else {
                long long next = (long long)v * 3 + 1;
                if (next > 2147483647LL) {
                    values[i] = 2147483647;
                } else {
                    values[i] = (int)next;
                }
            }

            ++step;
        }

        score += lane_sum * (lane + 1);
    }

    score += (long long)filled * 17 - (long long)conflicts * 13;
    if (score > 2147483647LL) {
        return 2147483647;
    }
    if (score < -2147483647LL - 1LL) {
        return -2147483647 - 1;
    }
    return (int)score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int repair_strided_sequence(int *values, int n, int stride, int max_value, int missing_value, int *used_all, int *used_by_lane)
{
    if (!values || !used_all || !used_by_lane || n <= 0 || stride <= 0 || max_value <= 0) {
        return -1;
    }

    int width = max_value + 1;
    for (int v = 0; v < width;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(width - v));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(used_all + v, zeros, vl);
        v += (int)vl;
    }
    for (int lane = 0; lane < stride; ++lane) {
        int *lane_set = used_by_lane + lane * width;
        for (int v = 0; v < width;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - v));
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(lane_set + v, zeros, vl);
            v += (int)vl;
        }
    }

    int conflicts = 0;
    for (int i = 0; i < n; ++i) {
        int v = values[i];
        if (v == missing_value) {
            continue;
        }
        if (v < 1 || v > max_value) {
            return -2;
        }

        int lane = i % stride;
        int *lane_set = used_by_lane + lane * width;
        if (used_all[v] || lane_set[v]) {
            values[i] = missing_value;
            ++conflicts;
            continue;
        }

        used_all[v] = 1;
        lane_set[v] = 1;
    }

    int filled = 0;
    for (int i = 0; i < n; ++i) {
        if (values[i] != missing_value) {
            continue;
        }

        int lane = i % stride;
        int *lane_set = used_by_lane + lane * width;
        int chosen = 0;

        for (int v = 1; v <= max_value; ++v) {
            if (!used_all[v] && !lane_set[v]) {
                chosen = v;
                break;
            }
        }

        if (chosen == 0) {
            for (int v = 1; v <= max_value; ++v) {
                if (!lane_set[v]) {
                    chosen = v;
                    break;
                }
            }
        }

        if (chosen == 0) {
            return -3;
        }

        values[i] = chosen;
        used_all[chosen] = 1;
        lane_set[chosen] = 1;
        ++filled;
    }

    long long score = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int int_max = 2147483647;
    const int sat_threshold = 715827882;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vintmax = __riscv_vmv_v_x_i32m1(int_max, vlmax);
    vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int lane = 0; lane < stride; ++lane) {
        int count = 0;
        if (lane < n) {
            count = ((n - 1 - lane) / stride) + 1;
        }

        vint64m2_t vacc = vzero64;
        for (int step = 0; step < count; step += (int)vlmax) {
            int remaining = count - step;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            int *base = values + lane + step * stride;
            vint32m1_t vv = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);
            vv = __riscv_vmerge_vvm_i32m1(vzero, vv, m, vlmax);

            vuint32m1_t gidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)step, vlmax);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(gidx, 1u, vlmax);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(parity, 0u, vlmax);

            vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vlmax);
            vint32m1_t vsigned = __riscv_vmerge_vvm_i32m1(vv, vneg, modd, vlmax);
            vacc = __riscv_vwadd_wv_i64m2(vacc, vsigned, vlmax);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vv, 1, vlmax);

            vint32m1_t v3 = __riscv_vmul_vx_i32m1(vv, 3, vlmax);
            v3 = __riscv_vadd_vx_i32m1(v3, 1, vlmax);

            vbool32_t msat = __riscv_vmsgt_vx_i32m1_b32(vv, sat_threshold, vlmax);
            vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(v3, vintmax, msat, vlmax);

            vint32m1_t voddmask = __riscv_vand_vx_i32m1(vv, 1, vlmax);
            vbool32_t moddv = __riscv_vmsne_vx_i32m1_b32(voddmask, 0, vlmax);
            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vhalf, vodd, moddv, vlmax);

            __riscv_vsse32_v_i32m1_m(m, base, byte_stride, vnew, vlmax);
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        long long lane_sum = 0;
        __riscv_vse64_v_i64m1((int64_t *)&lane_sum, red, 1);

        score += lane_sum * (long long)(lane + 1);
    }

    score += (long long)filled * 17 - (long long)conflicts * 13;
    if (score > 2147483647LL) {
        return 2147483647;
    }
    if (score < -2147483647LL - 1LL) {
        return -2147483647 - 1;
    }
    return (int)score;
}
