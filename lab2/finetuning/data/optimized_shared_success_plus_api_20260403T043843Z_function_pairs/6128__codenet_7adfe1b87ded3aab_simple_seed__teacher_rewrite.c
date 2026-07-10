/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6128
 * Dataset record id: teacher::codenet_7adfe1b87ded3aab_simple_seed::whitelist_strict_v1
 * sample_id: codenet_7adfe1b87ded3aab_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int simple_seed_step(int *v, int n) {
    int ans = 0;
    for (int i = 0; i < n; ++i) {
        int b = i * 6;
        int x = v[b];
        int ok = (x != 0) & (v[b + 1] == x) & (v[b + 2] == x) & (v[b + 3] == x) & (v[b + 4] == x);
        ans += ok * 5 * x;
        v[b] *= 1 - ok;
        v[b + 1] *= 1 - ok;
        v[b + 2] *= 1 - ok;
        v[b + 3] *= 1 - ok;
        v[b + 4] *= 1 - ok;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_step(int *v, int n)
{
    if (n <= 0) {
        return 0;
    }

    const ptrdiff_t group_stride_elems = 6;
    const ptrdiff_t group_stride_bytes = group_stride_elems * (ptrdiff_t)sizeof(int32_t);

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl_acc);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int32_t *base = (int32_t *)(v + (ptrdiff_t)i * group_stride_elems);

        vint32m1_t vx0 = __riscv_vlse32_v_i32m1(base + 0, group_stride_bytes, vl);
        vint32m1_t vx1 = __riscv_vlse32_v_i32m1(base + 1, group_stride_bytes, vl);
        vint32m1_t vx2 = __riscv_vlse32_v_i32m1(base + 2, group_stride_bytes, vl);
        vint32m1_t vx3 = __riscv_vlse32_v_i32m1(base + 3, group_stride_bytes, vl);
        vint32m1_t vx4 = __riscv_vlse32_v_i32m1(base + 4, group_stride_bytes, vl);

        vbool32_t mok = __riscv_vmsne_vx_i32m1_b32(vx0, 0, vl);
        mok = __riscv_vmand_mm_b32(mok, __riscv_vmseq_vv_i32m1_b32(vx1, vx0, vl), vl);
        mok = __riscv_vmand_mm_b32(mok, __riscv_vmseq_vv_i32m1_b32(vx2, vx0, vl), vl);
        mok = __riscv_vmand_mm_b32(mok, __riscv_vmseq_vv_i32m1_b32(vx3, vx0, vl), vl);
        mok = __riscv_vmand_mm_b32(mok, __riscv_vmseq_vv_i32m1_b32(vx4, vx0, vl), vl);

        vint64m2_t vx0_64 = __riscv_vsext_vf2_i64m2(vx0, vl);
        vint64m2_t vadd = __riscv_vmul_vx_i64m2(vx0_64, (int64_t)5, vl);
        vacc = __riscv_vadd_vv_i64m2_m(mok, vacc, vadd, vl);

        vx0 = __riscv_vmul_vx_i32m1_m(mok, vx0, (int32_t)0, vl);
        vx1 = __riscv_vmul_vx_i32m1_m(mok, vx1, (int32_t)0, vl);
        vx2 = __riscv_vmul_vx_i32m1_m(mok, vx2, (int32_t)0, vl);
        vx3 = __riscv_vmul_vx_i32m1_m(mok, vx3, (int32_t)0, vl);
        vx4 = __riscv_vmul_vx_i32m1_m(mok, vx4, (int32_t)0, vl);

        __riscv_vsse32_v_i32m1(base + 0, group_stride_bytes, vx0, vl);
        __riscv_vsse32_v_i32m1(base + 1, group_stride_bytes, vx1, vl);
        __riscv_vsse32_v_i32m1(base + 2, group_stride_bytes, vx2, vl);
        __riscv_vsse32_v_i32m1(base + 3, group_stride_bytes, vx3, vl);
        __riscv_vsse32_v_i32m1(base + 4, group_stride_bytes, vx4, vl);

        i += (int)vl;
    }

    int ans;
    {
        int64_t red_out[1];
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, (size_t)1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl_acc);
        __riscv_vse64_v_i64m1(red_out, vsum, (size_t)1);
        ans = (int)red_out[0];
    }
    return ans;
}
