/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1132
 * Dataset record id: teacher::codenet_27d840248d5ac1dd_simple_seed::grounded_direct_v1
 * sample_id: codenet_27d840248d5ac1dd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int update_ans(int r, int c, const int *b, int ans) {
    int temp = 0;
    for (int j = 0; j < c; j++) {
        int cnt = 0;
        for (int i = 0; i < r; i++) {
            if (b[i * c + j]) {
                cnt++;
            }
        }
        temp += (cnt > (r - cnt)) ? cnt : (r - cnt);
    }
    return (temp > ans) ? temp : ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_ans(int r, int c, const int *b, int ans)
{
    if (r <= 0 || c <= 0) {
        return (0 > ans) ? 0 : ans;
    }

    int temp = 0;
    int j = 0;
    while (j < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < r; ++i) {
            const int32_t *rowp = (const int32_t *)(b + (size_t)i * (size_t)c + (size_t)j);
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(nz, vcnt, 1, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vcnt, r, vl);
        vint32m1_t vscore = __riscv_vmax_vv_i32m1(vcnt, vother, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vscore, vzero, vl);

        int32_t chunk = 0;
        __riscv_vse32_v_i32m1(&chunk, vred, (size_t)1);
        temp += (int)chunk;

        j += (int)vl;
    }

    return (temp > ans) ? temp : ans;
}
