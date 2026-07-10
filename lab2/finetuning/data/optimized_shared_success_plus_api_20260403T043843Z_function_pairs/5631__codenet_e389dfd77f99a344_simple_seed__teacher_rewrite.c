/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5631
 * Dataset record id: teacher::codenet_e389dfd77f99a344_simple_seed::grounded_direct_v1
 * sample_id: codenet_e389dfd77f99a344_simple_seed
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
int sosuu(int n, const int *divisors, int count) {
    int is_prime = n > 1;
    for (int i = 0; i < count; ++i) {
        int d = divisors[i];
        int valid = (d >= 2) && (d <= n / d);
        int hit = valid && (n % d == 0);
        is_prime = is_prime & (1 - hit);
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sosuu(int n, const int *divisors, int count) {
    if (n <= 1) {
        return 0;
    }
    if (count <= 0) {
        return 1;
    }

    size_t nn = (size_t)count;
    size_t vl = __riscv_vsetvl_e32m1(nn);

    size_t i = 0;
    vint32m1_t vhits = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);

    for (; i + vl <= nn; i += vl) {
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(divisors + i), vl);

        vbool32_t ge2 = __riscv_vmsge_vx_i32m1_b32(vd, 2, vl);
        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vn, vd, vl);
        vbool32_t leqd = __riscv_vmsle_vv_i32m1_b32(vd, vq, vl);
        vbool32_t valid = __riscv_vmand_mm_b32(ge2, leqd, vl);

        vint32m1_t vr = __riscv_vrem_vv_i32m1(vn, vd, vl);
        vbool32_t rem0 = __riscv_vmseq_vx_i32m1_b32(vr, 0, vl);
        vbool32_t hit = __riscv_vmand_mm_b32(valid, rem0, vl);

        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, hit, vl);
        vhits = __riscv_vadd_vv_i32m1(vhits, inc, vl);
    }

    int hits_tail = 0;
    for (; i < nn; ++i) {
        int d = divisors[i];
        int valid = (d >= 2) && (d <= n / d);
        int hit = valid && (n % d == 0);
        hits_tail += hit;
    }

    vint32m1_t vhits_r = __riscv_vredsum_vs_i32m1_i32m1(vhits, vzero, vl);
    int32_t hits_vec = 0;
    size_t one = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&hits_vec, vhits_r, one);

    return ((int)hits_vec + hits_tail) == 0;
}
