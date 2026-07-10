/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6710
 * Dataset record id: teacher::codenet_30799382d77071fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_30799382d77071fd_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int count_nonzero_tiles(const int *tiles, int rows, int cols) {
    int i = 0;
    int n = rows * cols;
    int ret = 0;
    while (i < n) {
        ret += tiles[i] != 0;
        ++i;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_nonzero_tiles(const int *tiles, int rows, int cols)
{
    int n = rows * cols;
    int ret = 0;

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tiles + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vone, vl);

        i += (int)vl;
    }

    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero2, vlmax);
    int32_t sum_buf = 0;
    __riscv_vse32_v_i32m1(&sum_buf, vsum, (size_t)1);
    ret = (int)sum_buf;

    return ret;
}
