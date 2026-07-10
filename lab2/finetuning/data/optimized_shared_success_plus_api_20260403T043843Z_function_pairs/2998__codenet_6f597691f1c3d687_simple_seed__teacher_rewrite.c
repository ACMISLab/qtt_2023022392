/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2998
 * Dataset record id: teacher::codenet_6f597691f1c3d687_simple_seed::grounded_direct_v1
 * sample_id: codenet_6f597691f1c3d687_simple_seed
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
int count_special_odd_window(const int *arr, int n) {
    int cnt = 0;
    for (int i = n + 1; i <= 2 * n; ++i) {
        int v = arr[i];
        int is_three = (i == 3);
        int is_odd = (v & 1);
        cnt += is_three + (1 - is_three) * is_odd;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_special_odd_window(const int *arr, int n)
{
    int start = n + 1;
    int end = 2 * n;

    if (start > end) return 0;

    size_t len = (size_t)(end - start + 1);
    size_t vl = __riscv_vsetvl_e32m1(len);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const int32_t *p = (const int32_t *)(arr + start);
    size_t idx = 0;

    while (idx + vl <= len) {
        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
        vint32m1_t odd01 = __riscv_vand_vx_i32m1(v, 1, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, odd01, vl);
        idx += vl;
    }

    int tail_cnt = 0;
    for (; idx < len; ++idx) {
        tail_cnt += (p[idx] & 1);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t cnt = 0;
    __riscv_vse32_v_i32m1(&cnt, red, 1);
    cnt += tail_cnt;

    if (3 >= start && 3 <= end) {
        cnt += 1 - (arr[3] & 1);
    }

    return cnt;
}
