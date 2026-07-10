/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3113
 * Dataset record id: teacher::codenet_754fb23f86071c11_simple_seed::grounded_direct_v1
 * sample_id: codenet_754fb23f86071c11_simple_seed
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
int simple_seed(int *arr, int n, int y, int m) {
    int ans = 0;
    int upper = n < 1000 ? n : 1000;
    for (int i = y + 1; i < upper; ++i) {
        int add = (i % 3 == 0) ? 200 : 195;
        ans += add;
        arr[i] = arr[i] + add;
    }
    for (int i = m + 1; i <= 10; ++i) {
        if (y % 3 == 0) ans += 20;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *arr, int n, int y, int m)
{
    int upper = n < 1000 ? n : 1000;
    int start = y + 1;

    int ans = 0;
    if (start < upper) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(upper - start));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = start; i < upper;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(upper - i));

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t vi = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), i, vl);
            vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vi, 3, vl);
            vbool32_t m_div3 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);

            vint32m1_t vadd = __riscv_vmv_v_x_i32m1(195, vl);
            vadd = __riscv_vmerge_vxm_i32m1(vadd, 200, m_div3, vl);

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
            v = __riscv_vadd_vv_i32m1(v, vadd, vl);
            __riscv_vse32_v_i32m1((int32_t *)(arr + i), v, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        ans += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    if ((y % 3) == 0 && m < 10) {
        ans += (10 - m) * 20;
    }

    return ans;
}
