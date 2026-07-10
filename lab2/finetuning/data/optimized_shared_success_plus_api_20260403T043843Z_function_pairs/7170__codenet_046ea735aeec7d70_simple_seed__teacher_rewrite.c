/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7170
 * Dataset record id: teacher::codenet_046ea735aeec7d70_simple_seed::whitelist_strict_v1
 * sample_id: codenet_046ea735aeec7d70_simple_seed
 * split: val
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
int simple_seed(int n, int *restrict a) {
    for (int i = 0; i < 10; ++i) {
        a[i] = 0;
    }
    while (n > 0) {
        a[n % 10] += 1;
        n /= 10;
    }
    int res = 0;
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int *restrict a)
{
    for (int i = 0; i < 10;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(a + i), vz, vl);
        i += (int)vl;
    }

    size_t block = __riscv_vsetvl_e32m1(10);

    while (n > 0) {
        int d = n % 10;
        int seg = (int)((unsigned)d / (unsigned)block);
        int base = seg * (int)block;
        int off = d - base;
        int rem = 10 - base;

        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)off, vl);

        int32_t *ap = (int32_t *)(a + base);
        vint32m1_t vcnt = __riscv_vle32_v_i32m1(ap, vl);
        vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
        __riscv_vse32_v_i32m1(ap, vcnt, vl);
        n /= 10;
    }

    int res = 0;
    return res;
}
