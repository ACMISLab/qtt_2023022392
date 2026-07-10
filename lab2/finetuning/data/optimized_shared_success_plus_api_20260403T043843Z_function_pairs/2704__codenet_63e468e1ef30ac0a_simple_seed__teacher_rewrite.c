/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2704
 * Dataset record id: teacher::codenet_63e468e1ef30ac0a_simple_seed::grounded_direct_v1
 * sample_id: codenet_63e468e1ef30ac0a_simple_seed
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
int simple_seed_func(int *arr, int m, int y, int d) {
    int s = 0;
    for (int i = 1; i < m; ++i) {
        int add = (y % 3 && !(i % 2)) ? 19 : 20;
        int v = arr[i] + add;
        arr[i] = v;
        s += v;
    }
    return s + d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_func(int *arr, int m, int y, int d)
{
    if (m <= 1) {
        return d;
    }

    int y_mod = (y % 3) != 0;
    size_t n = (size_t)(m - 1);
    size_t vlmax = __riscv_vsetvl_e32m1(n);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        if (!y_mod) {
            v = __riscv_vadd_vx_i32m1(v, 20, vl);
        } else {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vl);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);

            v = __riscv_vadd_vx_i32m1(v, 19, vl);
            v = __riscv_vadd_vx_i32m1_m(modd, v, 1, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(arr + i), v, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t partial = 0;
    __riscv_vse32_v_i32m1(&partial, red, 1);
    return (int)partial + d;
}
