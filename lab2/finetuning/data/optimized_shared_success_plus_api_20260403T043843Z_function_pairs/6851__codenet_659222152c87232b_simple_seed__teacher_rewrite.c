/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6851
 * Dataset record id: teacher::codenet_659222152c87232b_simple_seed::grounded_direct_v1
 * sample_id: codenet_659222152c87232b_simple_seed
 * split: val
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
void update_ans_simple(const int *n_arr, const int *y_arr, const int *z_arr, int *ans_arr, int len) {
    for (int i = 0; i < len; ++i) {
        int y = y_arr[i];
        int z = z_arr[i];
        int n = n_arr[i];
        int cand = y + z + (n - y * y - z * z * z);
        if (cand < ans_arr[i]) {
            ans_arr[i] = cand;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_ans_simple(const int *n_arr, const int *y_arr, const int *z_arr, int *ans_arr, int len)
{
    const int32_t *n32 = (const int32_t *)n_arr;
    const int32_t *y32 = (const int32_t *)y_arr;
    const int32_t *z32 = (const int32_t *)z_arr;
    int32_t *ans32 = (int32_t *)ans_arr;

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1(y32 + i, vl);
        vint32m1_t vz = __riscv_vle32_v_i32m1(z32 + i, vl);
        vint32m1_t vn = __riscv_vle32_v_i32m1(n32 + i, vl);
        vint32m1_t vans = __riscv_vle32_v_i32m1(ans32 + i, vl);

        vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vl);
        vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vl);
        vint32m1_t vz3 = __riscv_vmul_vv_i32m1(vz2, vz, vl);

        vint32m1_t vcand = __riscv_vsub_vv_i32m1(vn, vy2, vl);
        vcand = __riscv_vsub_vv_i32m1(vcand, vz3, vl);
        vcand = __riscv_vadd_vv_i32m1(vcand, vy, vl);
        vcand = __riscv_vadd_vv_i32m1(vcand, vz, vl);

        vint32m1_t vout = __riscv_vmin_vv_i32m1(vans, vcand, vl);
        __riscv_vse32_v_i32m1(ans32 + i, vout, vl);

        i += (int)vl;
    }
}
