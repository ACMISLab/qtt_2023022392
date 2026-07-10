/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0360
 * Dataset record id: teacher::codenet_04f1f187c0bfc2ed_variant_a::grounded_direct_v1
 * sample_id: codenet_04f1f187c0bfc2ed_variant_a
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
long long sieve_stride_conditional_sum(const int *data, int *active, int n, int stride, int floor_value)
{
    if (data == 0 || active == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = *(data + i * stride);
        active[i] = (v >= floor_value) ? 1 : 0;
    }

    if (n > 0) active[0] = 0;
    if (n > 1) active[1] = 0;

    for (int i = 2; i * i < n; ++i) {
        if (active[i]) {
            int pivot = *(data + i * stride);
            for (int j = i + i; j < n; j += i) {
                int v = *(data + j * stride);
                if (v <= pivot || ((j - i) % 3 == 0)) {
                    active[j] = 0;
                }
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        int v = *(data + i * stride);
        if (active[i]) {
            sum += v;
        } else if ((i & 1) == 0) {
            sum -= v;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sieve_stride_conditional_sum(const int *data, int *active, int n, int stride, int floor_value)
{
    if (data == 0 || active == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)i * stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t m = __riscv_vmsge_vx_i32m1_b32(v, (int32_t)floor_value, vl);
        vint32m1_t actv = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(active + i), actv, vl);
        i += (int)vl;
    }

    if (n > 0) active[0] = 0;
    if (n > 1) active[1] = 0;

    for (int i = 2; i * i < n; ++i) {
        if (active[i]) {
            int pivot = *(data + i * stride);
            for (int j = i + i; j < n; j += i) {
                int v = *(data + j * stride);
                if (v <= pivot || ((j - i) % 3 == 0)) {
                    active[j] = 0;
                }
            }
        }
    }

    long long sum = 0;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32mf2((size_t)(n - i));
        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)i * stride);

        vint32mf2_t v = __riscv_vlse32_v_i32mf2(base, byte_stride, vl);
        vint32mf2_t a = __riscv_vle32_v_i32mf2((const int32_t *)(active + i), vl);
        vbool64_t m_active = __riscv_vmsne_vx_i32mf2_b64(a, 0, vl);

        vuint32mf2_t vid = __riscv_vid_v_u32mf2(vl);
        vuint32mf2_t lane_parity = __riscv_vand_vx_u32mf2(vid, 1u, vl);
        vbool64_t m_even = __riscv_vmseq_vx_u32mf2_b64(lane_parity, (unsigned int)(i & 1), vl);
        vbool64_t m_neg = __riscv_vmand_mm_b64(m_even, __riscv_vmnot_m_b64(m_active, vl), vl);

        vint32mf2_t term32 = __riscv_vmv_v_x_i32mf2(0, vl);
        term32 = __riscv_vmerge_vvm_i32mf2(term32, v, m_active, vl);
        term32 = __riscv_vmerge_vvm_i32mf2(term32, __riscv_vneg_v_i32mf2(v, vl), m_neg, vl);

        vint64m1_t term64 = __riscv_vwadd_vx_i64m1(term32, 0, vl);
        vint64m1_t vred =
            __riscv_vredsum_vs_i64m1_i64m1(term64, __riscv_vmv_v_x_i64m1(0, vl), vl);
        int64_t partial[1];
        __riscv_vse64_v_i64m1(partial, vred, 1);
        sum += (long long)partial[0];

        i += (int)vl;
    }

    return sum;
}
