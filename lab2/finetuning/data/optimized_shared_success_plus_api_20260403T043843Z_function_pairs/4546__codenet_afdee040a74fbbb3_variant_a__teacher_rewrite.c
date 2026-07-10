/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4546
 * Dataset record id: teacher::codenet_afdee040a74fbbb3_variant_a::grounded_direct_v1
 * sample_id: codenet_afdee040a74fbbb3_variant_a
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
long long reduce_masked_stride(const int *data, int n, int stride, int cutoff, unsigned char *mask) {
    if (data == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = (data[i] <= cutoff) ? 1u : 0u;
    }

    for (int gap = 2; gap * gap < n; ++gap) {
        if (mask[gap] == 0) {
            continue;
        }
        int start = gap * gap;
        for (int j = start; j < n; j += gap) {
            if (((j - start) / gap) % 2 == 0 || data[j] > cutoff) {
                mask[j] = 0;
            }
        }
    }

    long long total = 0;
    for (int k = 0; k < n; k += stride) {
        if (mask[k]) {
            total += *(data + k);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_masked_stride(const int *data, int n, int stride, int cutoff, unsigned char *mask)
{
    if (data == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t vdata = __riscv_vle32_v_i32m4(data + i, vl);
        vbool8_t mle = __riscv_vmsle_vx_i32m4_b8(vdata, cutoff, vl);
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t vout = __riscv_vmerge_vxm_u8m1(vzero, 1, mle, vl);
        __riscv_vse8_v_u8m1(mask + i, vout, vl);
        i += (int)vl;
    }

    for (int gap = 2; gap * gap < n; ++gap) {
        if (mask[gap] == 0) {
            continue;
        }
        int start = gap * gap;
        for (int j = start; j < n; j += gap) {
            if (((j - start) / gap) % 2 == 0 || data[j] > cutoff) {
                mask[j] = 0;
            }
        }
    }

    size_t count = (size_t)((n - 1) / stride + 1);
    size_t vlmax = __riscv_vsetvl_e32m4(count);

    vint64m8_t vacc = __riscv_vmv_v_x_i64m8(0, vlmax);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t processed = 0;
    size_t k = 0;
    while (processed + vlmax <= count) {
        vint32m4_t vdata32 = __riscv_vlse32_v_i32m4(data + k, byte_stride, vlmax);
        vuint8m1_t vmask = __riscv_vlse8_v_u8m1(mask + k, (ptrdiff_t)stride, vlmax);
        vbool8_t men = __riscv_vmsne_vx_u8m1_b8(vmask, 0, vlmax);
        vint64m8_t vdata64 = __riscv_vwadd_vx_i64m8(vdata32, 0, vlmax);
        vacc = __riscv_vadd_vv_i64m8_m(men, vacc, vdata64, vlmax);

        processed += vlmax;
        k += vlmax * (size_t)stride;
    }

    long long tail_sum = 0;
    for (; processed < count; ++processed, k += (size_t)stride) {
        if (mask[k]) {
            tail_sum += (long long)data[k];
        }
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m8_i64m1(vacc, vzero, vlmax);
    long vec_total = 0;
    __riscv_vse64_v_i64m1(&vec_total, vsum, 1);

    long long total = (long long)vec_total + tail_sum;

    return total;
}
