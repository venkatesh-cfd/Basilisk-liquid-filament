// ---------------------------------------------------------------------------------------
// Basilisk code for simulating two-phase Liquid Filament Retraction Dynamics
// with surface tension effects in an axisymmetric setup.
// ---------------------------------------------------------------------------------------

#include "axi.h"
#include "navier-stokes/centered.h"
#include "two-phase.h"
#include "tension.h"
#include "view.h"
#include "output.h"

// ------------------------------------------------------------------
// Grid and problem parameters
// ------------------------------------------------------------------
#define LEVEL 11                   // Grid resolution
#define R0 0.633274                    // Initial filament radius
#define A 15.0                    // Aspect ratio
#define LAMBDA 3                  // Blob ratio
#define Oh 1                    // Ohnesorge number
#define L (A * R0)                // Filament Length
#define L0 (3 * R0 + L + 3 * R0)  // Domain size
#define Rb LAMBDA * R0            // Blob radius
#define l R0 * (A - LAMBDA - 1)

// Density and viscosity ratios
#define RHO_RATIO 0.001
#define MU_RATIO  0.01
#define RHO 1.0

// Required time
#define tend 20.0
#define tout_interface 0.4
#define tout_tippos 0.002
#define tout_field 0.5
#define tout_neck 0.002

// Error tolerances for AMR
#define uemax 0.0005
#define femax 0.0005

// ------------------------------------------------------------------
// Geometry setup
// ------------------------------------------------------------------
double geometry (double x, double y) {
  double Line_top   = y - R0;
  double Line_left  = x - (4*R0);
  double Line_right = x - (4*R0 + l);
  double rectangle = min(min(-Line_top, -Line_right), Line_left);
  double Circle_small = sq(x - (4*R0)) + sq(y) - sq(R0);
  double Circle_big   = sq(x - (4*R0 + l)) + sq(y) - sq(Rb);
  double shape = max(rectangle, -Circle_big);
  shape = max(shape, -Circle_small);
  return shape;
}

// ------------------------------------------------------------------
// Main program
// ------------------------------------------------------------------
int main() {
  size(L0);
  init_grid(1 << LEVEL);

  rho1 = RHO;
  rho2 = RHO * RHO_RATIO;
  mu1 = Oh;
  mu2 = Oh * MU_RATIO;
  f.sigma = 1.0;

//--------------------------------------------------------
//  Outflow (open) Boundaries
//--------------------------------------------------------

  //Left boundary
  u.n[left] = neumann (0.);
  p[left] = dirichlet (0.);
  pf[left] = dirichlet (0.);
  f[left] = neumann(0.);

  //Right boundary
  u.n[right] = neumann (0.);
  p[right] = dirichlet (0.);
  pf[right] = dirichlet (0.);
  f[right] = neumann(0.);

  //Top boundary
  u.n[top] = neumann (0.);
  p[top] = dirichlet (0.);
  pf[top] = dirichlet (0.);
  f[top] = neumann(0.);

  TOLERANCE = 1e-5;

  run();                    // Start simulation loop
}

// ------------------------------------------------------------------
// Initialize filament geometry
// ------------------------------------------------------------------
event init(t = 0) {
  fraction(f, geometry(x, y));
}

// Adaptive mesh refinement (AMR)
event adapt (i++) {
  scalar ff[];
  foreach()
    ff[] = f[];
  boundary({ff});
  adapt_wavelet({ff, f, u}, (double[]){femax, femax, uemax, uemax}, LEVEL);
}

// ------------------------------------------------------------------
// Save interface evolution as images and data files
// ------------------------------------------------------------------
event images (t += tout_interface) {
  if (pid() == 0) {
    view (tx = -0.5, ty = -0.5);
    draw_vof("f");
    save("vof.mp4");

    char datname[100];
    sprintf(datname, "interface_%.2f.dat", t);
    FILE *fp = fopen(datname, "w");
    if (fp) {
      output_facets(f, fp);
      fclose(fp);
    } 
  }
}

// ------------------------------------------------------------------
// Track filament tips (x-min, x-max)
// ------------------------------------------------------------------
event tip_position (t += tout_tippos) {
  scalar pos[];
  position(f, pos, (coord){1, 0});
  boundary({pos}); 

  double xmax = statsf(pos).max;
  double xmin = statsf(pos).min;

  if (pid() == 0) {
    static FILE *fp = NULL;
    if (!fp) fp = fopen("tip_positions.dat", "w");
    if (fp) {
      fprintf(fp, "%g %g %g\n", t, xmax, xmin);
      fflush(fp);
    }
  }
}

// -----------------------------------------------------------
// Compute minimum radius (r_min) as a function of time
// -----------------------------------------------------------
event track_neck (t += tout_neck)
{
    static bool broken = false;

    if (broken)
        return;

    scalar xpos[], ypos[];
    position(f, xpos, (coord){1, 0});
    position(f, ypos, (coord){0, 1});

    boundary({xpos, ypos});

    double xmin = statsf(xpos).min;
    double xmax = statsf(xpos).max;

    double rmin = HUGE;
    double xNeck = 0.0;

    foreach(reduction(min:rmin) reduction(min:xNeck))
    {
        if (xpos[] != nodata && ypos[] != nodata)
        {
            double xi = xpos[];
            double yi = ypos[];

            if (xi > xmin + R0 && xi < xmax - R0 && yi > 0)
            {
                if (yi < rmin) {
                    rmin = yi;
                    xNeck = xi;
                }
            }
        }
    }

    if (!broken && rmin < (1.0 / (1 << LEVEL))) {
        broken = true;
        if (pid() == 0)
          printf("Neck has broken at time t = %g, x = %g, rmin = %g\n", t, xNeck, rmin);
    }

    if (pid() == 0) {
      static FILE *fp = NULL;
      if (!fp)
        fp = fopen("neck_radius.dat", "w");
      if (fp) {
        fprintf(fp, "%g %g %g\n", t, xNeck, rmin);
        fflush(fp);
      }
    }
}

// ------------------------------------------------------------------
// Save velocity, pressure, and vorticity fields
// ------------------------------------------------------------------
event output_fields_data (t = 0; t <= tend; t += tout_field) {
  scalar omega[];
  vorticity(u, omega);

  char name[128];
  sprintf(name, "fields_rank%d_%.2f.dat", pid(), t);
  FILE *fp = fopen(name, "w");
  if (fp) {
    output_field({u.x, u.y, p, omega, f}, fp, linear = true);
    fclose(fp);
  }
}

// ------------------------------------------------------------------
// End of Simulation
// ------------------------------------------------------------------
event end(t = tend) {
  dump("restart");
  if (pid() == 0)
    printf("Simulation complete at t = %g\n", t);
}

