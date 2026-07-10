/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3541
 * Dataset record id: teacher::codenet_87d54cb4bf8fa972_simple_seed::grounded_direct_v1
 * sample_id: codenet_87d54cb4bf8fa972_simple_seed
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
int collect_pairs_count(const int *tarou, const int *hanako, int n, int sub, int flag){
    int a = sub / 2;
    int count = 0;
    int sign = flag ? 1 : -1;
    for(int i = 0; i < n; ++i){
        int diff = sign * (tarou[i] - hanako[i]);
        count += (diff == a);
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_pairs_count(const int *tarou, const int *hanako, int n, int sub, int flag)
{
    int a = sub / 2;
    if (n <= 0) return 0;

    size_t nn = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(nn);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t i = 0; i < nn; ) {
        size_t vl = __riscv_vsetvl_e32m1(nn - i);

        vint32m1_t vtarou = __riscv_vle32_v_i32m1((const int32_t *)(tarou + i), vl);
        vint32m1_t vhanako = __riscv_vle32_v_i32m1((const int32_t *)(hanako + i), vl);

        vint32m1_t vdiff;
        if (flag) {
            vdiff = __riscv_vsub_vv_i32m1(vtarou, vhanako, vl);
        } else {
            vdiff = __riscv_vsub_vv_i32m1(vhanako, vtarou, vl);
        }

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vdiff, (int32_t)a, vl);
        vint32m1_t vcnt32 = __riscv_vmerge_vxm_i32m1(vzero32, 1, meq, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwadd_vx_i64m2(vcnt32, 0, vl), vl);

        i += vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(vsum);
}
