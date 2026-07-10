/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1313
 * Dataset record id: teacher::codenet_2ede61728c38101a_simple_seed::grounded_direct_v1
 * sample_id: codenet_2ede61728c38101a_simple_seed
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
int Get(int *a, int n) {
    int res = 0;
    for (int i = 0; i + 2 < n; ++i) {
        int x0 = a[i];
        int x1 = a[i + 1];
        int x2 = a[i + 2];
        int hit = (x0 != 0) & (x0 == x1) & (x0 == x2);
        res += x0 * 3 * hit;
        a[i] = x0 * (1 - hit);
        a[i + 1] = x1 * (1 - hit);
        a[i + 2] = x2 * (1 - hit);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int Get(int *a, int n)
{
    int res = 0;
    if (n < 3)
        return 0;

    const int32_t *a32r = (const int32_t *)a;
    int32_t *a32w = (int32_t *)a;

    int i = 0;
    while (i + 2 < n) {
        size_t remaining_starts = (size_t)(n - 2 - i);
        size_t vl = __riscv_vsetvl_e32m1(remaining_starts);

        vint32m1_t v0 = __riscv_vle32_v_i32m1(a32r + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(a32r + i + 1, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(a32r + i + 2, vl);

        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);
        vbool32_t meq01 = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
        vbool32_t meq12 = __riscv_vmseq_vv_i32m1_b32(v1, v2, vl);
        vbool32_t mhit = __riscv_vmand_mm_b32(mnz, meq01, vl);
        mhit = __riscv_vmand_mm_b32(mhit, meq12, vl);

        long first = __riscv_vfirst_m_b32(mhit, vl);
        if (first < 0) {
            i += (int)vl;
            continue;
        }

        int pos = i + (int)first;
        int32_t x0 = a32w[pos];
        res += (int)(x0 * 3);

        size_t vl3 = __riscv_vsetvl_e32m1((size_t)3);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1((int32_t)0, vl3);
        __riscv_vse32_v_i32m1(a32w + pos, vz, vl3);
        i = pos + 3;
    }

    return res;
}
