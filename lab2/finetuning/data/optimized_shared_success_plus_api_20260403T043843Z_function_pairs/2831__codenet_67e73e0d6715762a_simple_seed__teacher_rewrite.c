/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2831
 * Dataset record id: teacher::codenet_67e73e0d6715762a_simple_seed::grounded_direct_v1
 * sample_id: codenet_67e73e0d6715762a_simple_seed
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
void binary_step_update(int *a, int *b, const int *x, int n) {
    int i = 0;
    while (i < n) {
        int m = (a[i] + b[i]) / 2;
        if (m * m > x[i])
            b[i] = m;
        else
            a[i] = m;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void binary_step_update(int *a, int *b, const int *x, int n)
{
    if (n <= 0) {
        return;
    }

    const uintptr_t bytes = (uintptr_t)n * sizeof(int);
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    const uintptr_t x0 = (uintptr_t)x;
    const uintptr_t a1 = a0 + bytes;
    const uintptr_t b1 = b0 + bytes;
    const uintptr_t x1 = x0 + bytes;

    if (((a0 < b1) && (b0 < a1) && (a != b)) ||
        ((a0 < x1) && (x0 < a1) && (a != x)) ||
        ((b0 < x1) && (x0 < b1) && (b != x))) {
        for (int i = 0; i < n; ++i) {
            int m = (a[i] + b[i]) / 2;
            if (m * m > x[i])
                b[i] = m;
            else
                a[i] = m;
        }
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + i), vl);
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vint32m1_t vsum = __riscv_vadd_vv_i32m1(va, vb, vl);
        vint32m1_t vm = __riscv_vdiv_vx_i32m1(vsum, 2, vl);
        vint32m1_t vmm = __riscv_vmul_vv_i32m1(vm, vm, vl);

        vbool32_t mb = __riscv_vmsgt_vv_i32m1_b32(vmm, vx, vl);
        vbool32_t ma = __riscv_vmsle_vv_i32m1_b32(vmm, vx, vl);
        __riscv_vse32_v_i32m1_m(mb, (int32_t *)(b + i), vm, vl);
        __riscv_vse32_v_i32m1_m(ma, (int32_t *)(a + i), vm, vl);

        i += (int)vl;
    }
}
