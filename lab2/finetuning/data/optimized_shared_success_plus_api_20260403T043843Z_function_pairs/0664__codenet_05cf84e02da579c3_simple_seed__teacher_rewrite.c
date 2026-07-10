/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0664
 * Dataset record id: teacher::codenet_05cf84e02da579c3_simple_seed::grounded_direct_v1
 * sample_id: codenet_05cf84e02da579c3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int sum_segment_bfs(const int *sx, const int *sy, int n, int (*bfs)(int, int, int, int)) {
    int ans = 0;
    for (int i = 0; i < n; ++i) {
        ans += bfs(sx[i], sy[i], sx[i + 1], sy[i + 1]);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_segment_bfs(const int *sx, const int *sy, int n, int (*bfs)(int, int, int, int))
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t buf[vlmax];

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        for (size_t j = 0; j < vl; ++j) {
            int idx = i + (int)j;
            buf[j] = (int32_t)bfs(sx[idx], sy[idx], sx[idx + 1], sy[idx + 1]);
        }

        vint32m1_t vres = __riscv_vle32_v_i32m1(buf, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vres, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vsum, 1);
    return (int)tmp[0];
}
