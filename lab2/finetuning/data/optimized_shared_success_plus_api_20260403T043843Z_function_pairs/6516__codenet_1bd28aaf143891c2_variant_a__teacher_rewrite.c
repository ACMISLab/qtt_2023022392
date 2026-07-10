/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6516
 * Dataset record id: teacher::codenet_1bd28aaf143891c2_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1bd28aaf143891c2_variant_a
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
int rebalance_strided_signal(int *data, int n, int stride, int slack) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (slack < 0) {
        slack = 0;
    }

    int end = n - 1;
    while (end >= stride) {
        int last_change = -1;

        for (int i = stride; i <= end; i += stride) {
            int prev = i - stride;
            int diff = data[i] - data[prev];

            if (diff > slack) {
                int delta = (diff - slack + 1) / 2;
                data[i] -= delta;
                data[prev] += delta;
                last_change = i;
            }
        }

        if (last_change < 0) {
            break;
        }
        end = last_change - stride;
    }

    int sum = 0;
    for (int i = 0; i < n; i += stride) {
        sum += data[i];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_strided_signal(int *data, int n, int stride, int slack)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (slack < 0) {
        slack = 0;
    }

    int end = n - 1;
    while (end >= stride) {
        int last_change = -1;

        for (int i = stride; i <= end; i += stride) {
            int prev = i - stride;
            int diff = data[i] - data[prev];

            if (diff > slack) {
                int delta = (diff - slack + 1) / 2;
                data[i] -= delta;
                data[prev] += delta;
                last_change = i;
            }
        }

        if (last_change < 0) {
            break;
        }
        end = last_change - stride;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int elems = ((n - 1) / stride) + 1;

    const size_t vl = __riscv_vsetvl_e32m1((size_t)elems);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vacc = vzero;

    const int *p = data;
    int processed = 0;
    for (; processed + (int)vl <= elems; processed += (int)vl, p += (ptrdiff_t)vl * stride) {
        vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    const int tail = elems - processed;
    if (tail) {
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)tail, vl);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, p, byte_stride, vl);
        v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
