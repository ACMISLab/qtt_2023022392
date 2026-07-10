/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4871
 * Dataset record id: teacher::codenet_be9f225c773880d2_variant_a::grounded_direct_v1
 * sample_id: codenet_be9f225c773880d2_variant_a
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
int propagate_threshold_stride(const int *input, int n, int stride, int threshold, int *state, unsigned char *active) {
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        state[i] = input[i];
        active[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        if (state[i] >= threshold) {
            active[i] = 1;
            int delta = state[i] / 4 + 1;
            for (int j = i + stride; j < n; j += stride) {
                if (state[j] >= threshold) {
                    state[j] -= delta;
                } else {
                    state[j] += delta;
                }
            }
        } else if (i > 0 && active[i - 1]) {
            state[i] += state[i - 1] / 8;
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (active[i]) {
            sum += state[i];
        }
    }

    if (sum > 2147483647LL) {
        sum = 2147483647LL;
    } else if (sum < -2147483648LL) {
        sum = -2147483648LL;
    }
    return (int)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_threshold_stride(const int *input, int n, int stride, int threshold, int *state, unsigned char *active)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vle32_v_i32m1(input + i, vl);
        __riscv_vse32_v_i32m1(state + i, vin, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(active + i), vzero, vl);
        i += (int)vl;
    }

    const int stride_is_one = (stride == 1);
    const long byte_stride = (long)stride * (long)sizeof(int);

    for (int i = 0; i < n; ++i) {
        if (state[i] >= threshold) {
            active[i] = 1;
            int delta = state[i] / 4 + 1;
            int start = i + stride;
            if (start < n) {
                if (stride_is_one) {
                    int j = start;
                    while (j < n) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                        vint32m1_t vs = __riscv_vle32_v_i32m1(state + j, vl);
                        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vs, threshold, vl);
                        vint32m1_t vminus = __riscv_vsub_vx_i32m1(vs, delta, vl);
                        vint32m1_t vplus = __riscv_vadd_vx_i32m1(vs, delta, vl);
                        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vminus, vplus, lt, vl);
                        __riscv_vse32_v_i32m1(state + j, vout, vl);
                        j += (int)vl;
                    }
                } else {
                    int count = (n - 1 - start) / stride + 1;
                    for (int k = 0; k < count; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                        int *base = state + start + k * stride;
                        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vs, threshold, vl);
                        vint32m1_t vminus = __riscv_vsub_vx_i32m1(vs, delta, vl);
                        vint32m1_t vplus = __riscv_vadd_vx_i32m1(vs, delta, vl);
                        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vminus, vplus, lt, vl);
                        __riscv_vsse32_v_i32m1(base, byte_stride, vout, vl);
                        k += (int)vl;
                    }
                }
            }
        } else if (i > 0 && active[i - 1]) {
            state[i] += state[i - 1] / 8;
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vstate = __riscv_vle32_v_i32m1(state + i, vl);
        vuint8mf4_t vact = __riscv_vle8_v_u8mf4((const uint8_t *)(active + i), vl);
        vbool32_t m_act = __riscv_vmsne_vx_u8mf4_b32(vact, 0, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero32, vstate, m_act, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vsel, 0, vl), vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    long long sum =
        __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax));

    if (sum > 2147483647LL) {
        sum = 2147483647LL;
    } else if (sum < -2147483648LL) {
        sum = -2147483648LL;
    }
    return (int)sum;
}
