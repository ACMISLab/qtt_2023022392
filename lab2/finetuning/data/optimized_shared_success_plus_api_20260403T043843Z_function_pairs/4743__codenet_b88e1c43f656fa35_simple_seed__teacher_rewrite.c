/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4743
 * Dataset record id: teacher::codenet_b88e1c43f656fa35_simple_seed::grounded_direct_v1
 * sample_id: codenet_b88e1c43f656fa35_simple_seed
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
int column_majority_sum(const int *mmp, int n, int m) {
    int sum = 0;
    for (int j = 0; j < m; ++j) {
        int balance = -n;
        for (int i = 0; i < n; ++i) {
            balance += (mmp[i * m + j] != 0) * 2;
        }
        if (balance < 0) {
            balance = -balance;
        }
        sum += (n + balance) / 2;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(const int *mmp, int n, int m)
{
    if (m <= 0 || n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vlmax);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < m; j += (int)vlmax) {
        const size_t remaining = (size_t)m - (size_t)j;
        const vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)remaining, vlmax);

        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < n; ++i) {
            const int32_t *rowp = (const int32_t *)(mmp + (size_t)i * (size_t)m + (size_t)j);
            const vint32m1_t v = __riscv_vle32_v_i32m1_m(mvalid, rowp, vlmax);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
            mnz = __riscv_vmand_mm_b32(mnz, mvalid, vlmax);
            vcount = __riscv_vadd_vx_i32m1_m(mnz, vcount, 1, vlmax);
        }

        const vint32m1_t n_minus = __riscv_vsub_vv_i32m1(vn, vcount, vlmax);
        const vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vcount, n_minus, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(mvalid, vsum, vmaj, vlmax);
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vlmax);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, vred, 1);
    return (int)out;
}
