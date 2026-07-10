/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2872
 * Dataset record id: teacher::codenet_69af9b6c4e70abe9_variant_a::grounded_direct_v1
 * sample_id: codenet_69af9b6c4e70abe9_variant_a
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
int count_quadruple_sum_pattern(const int *data, int n, int stride, int target, int *index_score) {
    if (!data || !index_score || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        index_score[i] = 0;
    }

    int hits = 0;
    for (int a = 0; a < n; a += stride) {
        const int *pa = data + a;
        for (int b = a + stride; b < n; b += stride) {
            int partial_ab = *pa + data[b];
            for (int c = b + stride; c < n; c += stride) {
                int need = target - partial_ab - data[c];
                for (int d = c + stride; d < n; d += stride) {
                    int vd = data[d];
                    if (vd == need) {
                        ++hits;
                        index_score[d] += 3;
                    } else if (vd < need) {
                        index_score[d] += 1;
                    } else {
                        index_score[d] -= 1;
                    }
                }
            }
        }
    }

    int bonus = 0;
    for (int i = 0; i < n; i += stride) {
        if (index_score[i] > 0) {
            bonus += index_score[i];
        }
    }

    return hits + bonus;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_quadruple_sum_pattern(const int *data, int n, int stride, int target, int *index_score)
{
    if (!data || !index_score || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(index_score + i), vzero, vl);
        i += (int)vl;
    }

    const int32_t *dptr = (const int32_t *)data;
    int32_t *sptr = (int32_t *)index_score;
    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vhit = vzero;

    for (int a = 0; a < n; a += stride) {
        const int va = data[a];
        for (int b = a + stride; b < n; b += stride) {
            const int partial_ab = va + data[b];
            for (int c = b + stride; c < n; c += stride) {
                const int need = target - partial_ab - data[c];
                int d_index = c + stride;
                if (d_index >= n) {
                    continue;
                }

                int remaining = ((n - 1) - d_index) / stride + 1;
                while (remaining > 0) {
                    const vbool32_t mact =
                        __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                    const vint32m1_t vdata =
                        __riscv_vlse32_v_i32m1_m(mact, dptr + d_index, stride_bytes, vlmax);
                    vint32m1_t vscore =
                        __riscv_vlse32_v_i32m1_m(mact, sptr + d_index, stride_bytes, vlmax);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vdata, need, vlmax);
                    vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vdata, need, vlmax);
                    meq = __riscv_vmand_mm_b32(meq, mact, vlmax);
                    mlt = __riscv_vmand_mm_b32(mlt, mact, vlmax);

                    const vbool32_t mgt = __riscv_vmand_mm_b32(
                        __riscv_vmnot_m_b32(__riscv_vmor_mm_b32(meq, mlt, vlmax), vlmax),
                        mact, vlmax);

                    vscore = __riscv_vadd_vx_i32m1_m(meq, vscore, 3, vlmax);
                    vscore = __riscv_vadd_vx_i32m1_m(mlt, vscore, 1, vlmax);
                    vscore = __riscv_vsub_vx_i32m1_m(mgt, vscore, 1, vlmax);
                    __riscv_vsse32_v_i32m1_m(mact, sptr + d_index, stride_bytes, vscore, vlmax);

                    vhit = __riscv_vadd_vx_i32m1_m(meq, vhit, 1, vlmax);

                    d_index += (int)vlmax * stride;
                    remaining -= (int)vlmax;
                }
            }
        }
    }

    const int hits = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vhit, vzero, vlmax));

    vint64m2_t vbonus = __riscv_vmv_v_x_i64m2(0, vlmax);
    int b_index = 0;
    int b_remaining = (n - 1) / stride + 1;
    while (b_remaining > 0) {
        const vbool32_t mact = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)b_remaining, vlmax);
        const vint32m1_t vs = __riscv_vlse32_v_i32m1_m(mact, sptr + b_index, stride_bytes, vlmax);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vlmax);
        mpos = __riscv_vmand_mm_b32(mpos, mact, vlmax);
        vbonus = __riscv_vwmacc_vx_i64m2_m(mpos, vbonus, 1, vs, vlmax);

        b_index += (int)vlmax * stride;
        b_remaining -= (int)vlmax;
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vbonus_sum = __riscv_vredsum_vs_i64m2_i64m1(vbonus, vzero64, vlmax);
    const int bonus = (int)__riscv_vmv_x_s_i64m1_i64(vbonus_sum);

    return hits + bonus;
}
