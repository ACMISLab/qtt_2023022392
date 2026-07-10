/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1493
 * Dataset record id: teacher::codenet_3583b6ea94019efc_variant_a::grounded_direct_v1
 * sample_id: codenet_3583b6ea94019efc_variant_a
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
int fission_stride_conditional_reduce(const int *a, int n, int index, int stride, signed char *state, long long *accum) {
    if (!a || !state || !accum || n <= 0 || index < 0 || index >= n || stride <= 0) {
        return -1;
    }

    int pivot = a[index];
    long long sum = 0;
    int selected = 0;

    for (int i = 0; i < n; ++i) {
        if (i < index) {
            state[i] = '>';
        } else {
            state[i] = 0;
        }
    }

    for (int i = index; i < n; i += stride) {
        const int *cur = a + i;
        if (*cur > pivot) {
            state[i] = 1;
            sum += (long long)(*cur - pivot);
            selected++;
        } else if (*cur < pivot) {
            state[i] = -1;
            sum -= (long long)(pivot - *cur);
        } else {
            state[i] = 2;
        }
    }

    for (int i = 1; i < n; ++i) {
        if (state[i] == 0 && a[i] > a[i - 1]) {
            state[i] = 3;
            sum += (long long)(a[i] - a[i - 1]);
        }
    }

    *accum = sum;
    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fission_stride_conditional_reduce(const int *a, int n, int index, int stride, signed char *state, long long *accum)
{
    if (!a || !state || !accum || n <= 0 || index < 0 || index >= n || stride <= 0) {
        return -1;
    }

    int pivot = a[index];
    long long sum = 0;
    int selected = 0;

    {
        int i = 0;
        while (i < index) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(index - i));
            vint8m1_t vgt = __riscv_vmv_v_x_i8m1((signed char)'>', vl);
            __riscv_vse8_v_i8m1((int8_t *)(state + i), vgt, vl);
            i += (int)vl;
        }
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
            vint8m1_t vz = __riscv_vmv_v_x_i8m1(0, vl);
            __riscv_vse8_v_i8m1((int8_t *)(state + i), vz, vl);
            i += (int)vl;
        }
    }

    {
        int i = index;
        int count = (n - index + stride - 1) / stride;
        if (count > 0) {
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
            ptrdiff_t state_stride = (ptrdiff_t)stride;

            size_t vlmax = __riscv_vsetvl_e32mf2((size_t)count);
            vint64m1_t vsum_acc = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vsel_acc = __riscv_vmv_v_x_i64m1(0, vlmax);

            int remaining = count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32mf2((size_t)remaining);

                vint32mf2_t vcur;
                if (stride == 1) {
                    vcur = __riscv_vle32_v_i32mf2((const int32_t *)(a + i), vl);
                } else {
                    vcur = __riscv_vlse32_v_i32mf2((const int32_t *)(a + i), byte_stride, vl);
                }

                vbool64_t m_gt = __riscv_vmsgt_vx_i32mf2_b64(vcur, pivot, vl);
                vbool64_t m_lt = __riscv_vmslt_vx_i32mf2_b64(vcur, pivot, vl);

                vint8mf8_t vstate = __riscv_vmv_v_x_i8mf8((signed char)2, vl);
                vstate = __riscv_vmerge_vxm_i8mf8(vstate, (signed char)-1, m_lt, vl);
                vstate = __riscv_vmerge_vxm_i8mf8(vstate, (signed char)1, m_gt, vl);

                if (stride == 1) {
                    __riscv_vse8_v_i8mf8((int8_t *)(state + i), vstate, vl);
                } else {
                    __riscv_vsse8_v_i8mf8((int8_t *)(state + i), state_stride, vstate, vl);
                }

                vint32mf2_t vdiff = __riscv_vsub_vx_i32mf2(vcur, pivot, vl);
                vint64m1_t vdiff64 = __riscv_vwadd_vx_i64m1(vdiff, 0, vl);
                vsum_acc = __riscv_vadd_vv_i64m1(vsum_acc, vdiff64, vl);

                vint32mf2_t vsel32 = __riscv_vmv_v_x_i32mf2(0, vl);
                vsel32 = __riscv_vmerge_vxm_i32mf2(vsel32, 1, m_gt, vl);
                vint64m1_t vsel64 = __riscv_vwadd_vx_i64m1(vsel32, 0, vl);
                vsel_acc = __riscv_vadd_vv_i64m1(vsel_acc, vsel64, vl);

                remaining -= (int)vl;
                i += stride * (int)vl;
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vsum_red = __riscv_vredsum_vs_i64m1_i64m1(vsum_acc, vzero64, vlmax);
            int64_t sum_part = 0;
            __riscv_vse64_v_i64m1(&sum_part, vsum_red, (size_t)1);
            sum += (long long)sum_part;

            vint64m1_t vsel_red = __riscv_vredsum_vs_i64m1_i64m1(vsel_acc, vzero64, vlmax);
            int64_t sel_part = 0;
            __riscv_vse64_v_i64m1(&sel_part, vsel_red, (size_t)1);
            selected += (int)sel_part;
        }
    }

    {
        int i = 1;
        int count = n - 1;
        if (count > 0) {
            size_t vlmax = __riscv_vsetvl_e32mf2((size_t)count);
            vint64m1_t vsum_acc = __riscv_vmv_v_x_i64m1(0, vlmax);

            int remaining = count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32mf2((size_t)remaining);

                vint8mf8_t vs = __riscv_vle8_v_i8mf8((const int8_t *)(state + i), vl);
                vbool64_t m_state0 = __riscv_vmseq_vx_i8mf8_b64(vs, 0, vl);

                vint32mf2_t vcur = __riscv_vle32_v_i32mf2((const int32_t *)(a + i), vl);
                vint32mf2_t vprev = __riscv_vle32_v_i32mf2((const int32_t *)(a + i - 1), vl);
                vbool64_t m_gt = __riscv_vmsgt_vv_i32mf2_b64(vcur, vprev, vl);
                vbool64_t m = __riscv_vmand_mm_b64(m_state0, m_gt, vl);

                vs = __riscv_vmerge_vxm_i8mf8(vs, (signed char)3, m, vl);
                __riscv_vse8_v_i8mf8((int8_t *)(state + i), vs, vl);

                vint32mf2_t vdiff = __riscv_vsub_vv_i32mf2(vcur, vprev, vl);
                vint32mf2_t vsel = __riscv_vmv_v_x_i32mf2(0, vl);
                vsel = __riscv_vmerge_vvm_i32mf2(vsel, vdiff, m, vl);
                vint64m1_t vsel64 = __riscv_vwadd_vx_i64m1(vsel, 0, vl);
                vsum_acc = __riscv_vadd_vv_i64m1(vsum_acc, vsel64, vl);

                remaining -= (int)vl;
                i += (int)vl;
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vsum_red = __riscv_vredsum_vs_i64m1_i64m1(vsum_acc, vzero64, vlmax);
            int64_t sum_part = 0;
            __riscv_vse64_v_i64m1(&sum_part, vsum_red, (size_t)1);
            sum += (long long)sum_part;
        }
    }

    *accum = sum;
    return selected;
}
