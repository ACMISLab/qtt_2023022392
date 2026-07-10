/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3525
 * Dataset record id: teacher::codenet_86f267a3b5104d98_simple_seed::grounded_direct_v1
 * sample_id: codenet_86f267a3b5104d98_simple_seed
 * split: train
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
int mark_walkable_cells(const char *map, int *flag, int h, int w)
{
    int n = h * w;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        int walkable = map[i] != 'X';
        flag[i] = walkable;
        count += walkable;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_walkable_cells(const char *map, int *flag, int h, int w)
{
    int n = h * w;
    if (n <= 0) return 0;

    const int8_t *p = (const int8_t *)map;
    int32_t *out = (int32_t *)flag;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    int step = (int)vlmax;

    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vlmax);

    int i = 0;
    for (; i + step <= n; i += step) {
        vint8m1_t vch = __riscv_vle8_v_i8m1(p + i, vlmax);
        vbool8_t m = __riscv_vmsne_vx_i8m1_b8(vch, (int8_t)'X', vlmax);
        vint32m4_t vwalk = __riscv_vmerge_vxm_i32m4(vzero, 1, m, vlmax);
        __riscv_vse32_v_i32m4(out + i, vwalk, vlmax);
        vacc = __riscv_vadd_vv_i32m4(vacc, vwalk, vlmax);
    }

    int rem = n - i;
    if (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)rem);
        vint8m1_t vch = __riscv_vle8_v_i8m1(p + i, vl);
        vbool8_t m = __riscv_vmsne_vx_i8m1_b8(vch, (int8_t)'X', vl);
        vint32m4_t vwalk = __riscv_vmerge_vxm_i32m4(vzero, 1, m, vl);
        __riscv_vse32_v_i32m4(out + i, vwalk, vl);
        vacc = __riscv_vadd_vv_i32m4(vacc, vwalk, vl);
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero1, vlmax);
    int32_t count;
    __riscv_vse32_v_i32m1(&count, vsum, 1);
    return (int)count;
}
