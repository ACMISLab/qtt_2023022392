/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1686
 * Dataset record id: teacher::codenet_3c071ce5e0c1fc9d_variant_a::grounded_direct_v1
 * sample_id: codenet_3c071ce5e0c1fc9d_variant_a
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
int filter_reduce_stride(const int *arr, int size, int stride, int threshold, int *selected, int selected_cap, long long *reduction)
{
    int i;
    int count = 0;
    long long acc = 0;

    if (!arr || size <= 0 || stride <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    for (i = 0; i < size; i += stride) {
        int v = arr[i];
        if (v >= threshold) {
            acc += (long long)v;
            if (selected && count < selected_cap) {
                selected[count] = v - threshold;
            }
            count++;
        } else if ((v & 1) == 0) {
            acc -= (long long)(threshold - v);
        }
    }

    if (selected && selected_cap > 0 && count < selected_cap) {
        selected[count] = 0;
    }

    if (reduction) {
        *reduction = acc;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_reduce_stride(const int *arr, int size, int stride, int threshold, int *selected, int selected_cap, long long *reduction)
{
    if (!arr || size <= 0 || stride <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    const int n = (size + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const int n_full = (vlmax > 0) ? (n / (int)vlmax) * (int)vlmax : 0;

    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < n_full; k += (int)vlmax) {
        const int *base = arr + (ptrdiff_t)k * (ptrdiff_t)stride;
        const vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);

        const vbool32_t msel = __riscv_vmsge_vx_i32m1_b32(v, threshold, vlmax);
        const vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, threshold, vlmax);

        const vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vlmax);
        const vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vlmax);
        const vbool32_t mevenlt = __riscv_vmand_mm_b32(meven, mlt, vlmax);

        vcount = __riscv_vadd_vx_i32m1_m(msel, vcount, 1, vlmax);

        const vint32m1_t vminus = __riscv_vsub_vx_i32m1(v, threshold, vlmax);
        vint32m1_t contrib = vzero32;
        contrib = __riscv_vadd_vv_i32m1_m(mevenlt, contrib, vminus, vlmax);
        contrib = __riscv_vadd_vv_i32m1_m(msel, contrib, v, vlmax);

        const vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contrib, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib64, vlmax);
    }

    vint32m1_t vcount_red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero32, vlmax);
    int count = __riscv_vmv_x_s_i32m1_i32(vcount_red);

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vacc_red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    long long acc = __riscv_vmv_x_s_i64m1_i64(vacc_red);

    for (int t = n_full; t < n; ++t) {
        const int v = arr[t * stride];
        if (v >= threshold) {
            acc += (long long)v;
            count++;
        } else if ((v & 1) == 0) {
            acc += (long long)(v - threshold);
        }
    }

    if (selected && selected_cap > 0) {
        int out = 0;
        for (int i = 0; i < size; i += stride) {
            const int v = arr[i];
            if (v >= threshold) {
                if (out < selected_cap) {
                    selected[out] = v - threshold;
                }
                out++;
                if (out >= selected_cap && count >= selected_cap) {
                    break;
                }
            }
        }

        if (count < selected_cap) {
            selected[count] = 0;
        }
    }

    if (reduction) {
        *reduction = acc;
    }

    return count;
}
