/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5526
 * Dataset record id: teacher::codenet_db9d4ca9f60a81f3_simple_seed::grounded_direct_v1
 * sample_id: codenet_db9d4ca9f60a81f3_simple_seed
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
int solve(const int *arr, int n, int e){
  int min = 100000000;
  for(int z = 0; z < n && z * z * z <= e; ++z){
    int y = arr[z];
    int x = e - z * z * z - y * y;
    int sum = z + y + x;
    if(sum < min){
      min = sum;
    }
  }
  return min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *arr, int n, int e)
{
  int min = 100000000;

  if (n <= 0 || e < 0) return min;

  int m = 0;
  while (m < n) {
    long long z = (long long)m;
    long long z3 = z * z * z;
    if (z3 > (long long)e) break;
    ++m;
  }

  if (m <= 0) return min;

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
  vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)min, vlmax);

  for (int i = 0; i < m; ) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));

    vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t vz_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
    vint32m1_t vz = __riscv_vreinterpret_v_u32m1_i32m1(vz_u);

    vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vl);
    vint32m1_t vz3 = __riscv_vmul_vv_i32m1(vz2, vz, vl);
    vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vl);

    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vz, vy, vl);
    vsum = __riscv_vadd_vx_i32m1(vsum, (int32_t)e, vl);
    vsum = __riscv_vsub_vv_i32m1(vsum, vz3, vl);
    vsum = __riscv_vsub_vv_i32m1(vsum, vy2, vl);

    vmin = __riscv_vmin_vv_i32m1(vmin, vsum, vl);
    i += (int)vl;
  }

  vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)min, 1);
  vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
  min = __riscv_vmv_x_s_i32m1_i32(vred);

  return min;
}
