/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1114
 * Dataset record id: teacher::codenet_277e8d66121b2308_simple_seed::grounded_direct_v1
 * sample_id: codenet_277e8d66121b2308_simple_seed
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
int calc(const int *arr, int n, int v, int x){
    int count = 0;
    for(int i = 0; i < n; ++i){
        int scaled = arr[i] * (100 + x) / 100;
        count += (scaled == v);
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(const int *arr, int n, int v, int x)
{
    if (n <= 0) return 0;

    const int32_t mul = (int32_t)(100 + x);
    size_t n_sz = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(n_sz);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    size_t i = 0;
    size_t limit = n_sz - (n_sz % vl);
    for (; i < limit; i += vl) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vp = __riscv_vmul_vx_i32m1(va, mul, vl);
        vint32m1_t vs = __riscv_vdiv_vx_i32m1(vp, 100, vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vs, v, vl);
        vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t count_vec = 0;
    __riscv_vse32_v_i32m1(&count_vec, red, 1);

    int count = (int)count_vec;
    for (; i < n_sz; ++i) {
        int scaled = arr[i] * (int)mul / 100;
        count += (scaled == v);
    }

    return count;
}
