constexpr unsigned Dim = 3;
using T = double;
const char* TestName = "VortexInFourier3D";

#include "Ippl.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "datatypes.h"
#include "Utility/IpplTimings.h"
#include "VortexInFourier3DManager.h"
#include "test_cases/TestCaseSelection.hpp"

int main(int argc, char* argv[]) {
    ippl::initialize(argc, argv);
    {
        Inform msg(TestName);

        static IpplTimings::TimerRef mainTimer = IpplTimings::getTimer("total");
        IpplTimings::startTimer(mainTimer);

        if (argc < 8) {
            msg << "Usage: VortexInFourier3D nx ny nz np nt solver dump_freq [remesh_freq] "
                   "[--dt dt] [--method label] [--filter 0|1|2|3] "
                   "[--hou-li-alpha value] [--hou-li-exponent value] "
                   "[--test-case taylor_green_3d] [--viscosity 0.0] "
                   "[--remesh-freq frequency] [--diagnostics-freq frequency] "
                   "[--lcfl value] [--adaptive-lcfl] "
                   "[--final-time time] "
                   "[--snapshot-time time] (repeatable) "
                   "[--integrator euler|leapfrog|rk4] "
                   "[--rhs-consistency-time time] [--remesh-spectrum-dump] "
                   "[--pipeline-trace] [--pipeline-trace-freq frequency] "
                   "[--overallocate value] [--info level]"
                << endl;
            ippl::Comm->abort();
        }

        unsigned arg = 1;
        Vector_t<int, Dim> nr;
        for (unsigned d = 0; d < Dim; d++) {
            nr[d] = std::atoi(argv[arg++]);
        }

        const unsigned np = static_cast<unsigned>(std::atoi(argv[arg++]));
        const unsigned nt = static_cast<unsigned>(std::atoi(argv[arg++]));
        std::string solver = argv[arg++];
        const int dump_freq = std::atoi(argv[arg++]);

        double dt = 0.05;
        std::string method = "vif3d";
        std::string test_case = "taylor_green_3d";
        int spectral_filter = 0;
        double viscosity = 0.0;
        std::string time_integrator = "leapfrog";
        int remesh_freq = 0;
        int diagnostics_freq = 1;
        double lcfl = 1.0;
        bool adaptive_lcfl = false;
        double final_time = -1.0;
        std::vector<double> snapshot_times;
        double rhs_consistency_time = -1.0;
        bool remesh_spectrum_dump = false;
        bool pipeline_trace = false;
        int pipeline_trace_freq = 1;
        double hou_li_alpha = 36.0;
        int hou_li_exponent = 36;
        if (arg < static_cast<unsigned>(argc) && std::string(argv[arg]).rfind("--", 0) != 0) {
            remesh_freq = std::atoi(argv[arg++]);
        }

        while (arg < static_cast<unsigned>(argc)) {
            const std::string option = argv[arg++];
            if (option == "--dt" && arg < static_cast<unsigned>(argc)) {
                dt = std::atof(argv[arg++]);
            } else if (option == "--method" && arg < static_cast<unsigned>(argc)) {
                method = argv[arg++];
            } else if (option == "--test-case" && arg < static_cast<unsigned>(argc)) {
                test_case = alvine::normalizeTestCaseName(argv[arg++]);
            } else if (option == "--filter" && arg < static_cast<unsigned>(argc)) {
                spectral_filter = std::atoi(argv[arg++]);
            } else if (option == "--hou-li-alpha" && arg < static_cast<unsigned>(argc)) {
                hou_li_alpha = std::atof(argv[arg++]);
            } else if (option == "--hou-li-exponent" && arg < static_cast<unsigned>(argc)) {
                hou_li_exponent = std::atoi(argv[arg++]);
            } else if (option == "--viscosity" && arg < static_cast<unsigned>(argc)) {
                viscosity = std::atof(argv[arg++]);
                if (viscosity < 0.0) {
                    msg << "Viscosity must be non-negative." << endl;
                    ippl::Comm->abort();
                }
            } else if (option == "--remesh-freq" && arg < static_cast<unsigned>(argc)) {
                remesh_freq = std::atoi(argv[arg++]);
            } else if (option == "--diagnostics-freq" && arg < static_cast<unsigned>(argc)) {
                diagnostics_freq = std::atoi(argv[arg++]);
            } else if (option == "--lcfl" && arg < static_cast<unsigned>(argc)) {
                lcfl = std::atof(argv[arg++]);
            } else if (option == "--adaptive-lcfl") {
                adaptive_lcfl = true;
            } else if (option == "--final-time" && arg < static_cast<unsigned>(argc)) {
                final_time = std::atof(argv[arg++]);
            } else if (option == "--snapshot-time" && arg < static_cast<unsigned>(argc)) {
                snapshot_times.push_back(std::atof(argv[arg++]));
            } else if (option == "--rhs-consistency-time" && arg < static_cast<unsigned>(argc)) {
                rhs_consistency_time = std::atof(argv[arg++]);
            } else if (option == "--integrator" && arg < static_cast<unsigned>(argc)) {
                time_integrator = argv[arg++];
                std::transform(time_integrator.begin(), time_integrator.end(),
                               time_integrator.begin(),
                               [](unsigned char c) { return std::tolower(c); });
            } else if (option == "--remesh-spectrum-dump") {
                remesh_spectrum_dump = true;
            } else if (option == "--pipeline-trace") {
                pipeline_trace = true;
            } else if (option == "--pipeline-trace-freq" && arg < static_cast<unsigned>(argc)) {
                pipeline_trace_freq = std::atoi(argv[arg++]);
            } else if (option == "--dt") {
                msg << "Missing value after --dt" << endl;
                ippl::Comm->abort();
            } else if (option == "--method") {
                msg << "Missing value after --method" << endl;
                ippl::Comm->abort();
            } else if (option == "--test-case") {
                msg << "Missing value after --test-case" << endl;
                ippl::Comm->abort();
            } else if (option == "--filter") {
                msg << "Missing value after --filter" << endl;
                ippl::Comm->abort();
            } else if (option == "--hou-li-alpha") {
                msg << "Missing value after --hou-li-alpha" << endl;
                ippl::Comm->abort();
            } else if (option == "--hou-li-exponent") {
                msg << "Missing value after --hou-li-exponent" << endl;
                ippl::Comm->abort();
            } else if (option == "--viscosity") {
                msg << "Missing value after --viscosity" << endl;
                ippl::Comm->abort();
            } else if (option == "--remesh-freq") {
                msg << "Missing value after --remesh-freq" << endl;
                ippl::Comm->abort();
            } else if (option == "--diagnostics-freq") {
                msg << "Missing value after --diagnostics-freq" << endl;
                ippl::Comm->abort();
            } else if (option == "--lcfl") {
                msg << "Missing value after --lcfl" << endl;
                ippl::Comm->abort();
            } else if (option == "--final-time") {
                msg << "Missing value after --final-time" << endl;
                ippl::Comm->abort();
            } else if (option == "--rhs-consistency-time") {
                msg << "Missing value after --rhs-consistency-time" << endl;
                ippl::Comm->abort();
            } else if (option == "--integrator") {
                msg << "Missing value after --integrator" << endl;
                ippl::Comm->abort();
            } else if (option == "--pipeline-trace-freq") {
                msg << "Missing value after --pipeline-trace-freq" << endl;
                ippl::Comm->abort();
            } else if ((option == "--overallocate" || option == "-b" || option == "--info"
                        || option == "-i" || option == "--timer-fences")
                       && arg < static_cast<unsigned>(argc)) {
                ++arg;
            } else if (option == "--debug" || option == "-g") {
                // Already handled by ippl::initialize().
            } else {
                msg << "Unknown or incomplete option: " << option << endl;
                ippl::Comm->abort();
            }
        }

        if (!alvine::isSupportedTestCase(test_case)) {
            msg << "Invalid --test-case value " << test_case
                << ". Supported for this executable: taylor_green_3d." << endl;
            ippl::Comm->abort();
        }

        if (alvine::normalizeTestCaseName(test_case) != "taylor_green_3d") {
            msg << "VortexInFourier3D requires --test-case taylor_green_3d." << endl;
            ippl::Comm->abort();
        }

        if (spectral_filter < 0 || spectral_filter > 3) {
            msg << "Invalid --filter value " << spectral_filter
                << ". Use 0:no filter, 1:shape function, 2:Hou-Li, 3:2/3 cutoff."
                << endl;
            ippl::Comm->abort();
        }

        if (time_integrator != "euler" && time_integrator != "leapfrog" && time_integrator != "rk4") {
            msg << "Invalid --integrator value " << time_integrator
                << ". Use euler, leapfrog, or rk4." << endl;
            ippl::Comm->abort();
        }
        if (hou_li_alpha < 0.0) {
            msg << "Invalid --hou-li-alpha value " << hou_li_alpha
                << ". Use a non-negative value." << endl;
            ippl::Comm->abort();
        }
        if (hou_li_exponent <= 0) {
            msg << "Invalid --hou-li-exponent value " << hou_li_exponent
                << ". Use a positive integer." << endl;
            ippl::Comm->abort();
        }

        if (remesh_freq < 0) {
            msg << "Invalid --remesh-freq value " << remesh_freq
                << ". Use 0 to disable remeshing or a positive frequency." << endl;
            ippl::Comm->abort();
        }

        if (diagnostics_freq < 0) {
            msg << "Invalid --diagnostics-freq value " << diagnostics_freq
                << ". Use 0 to disable diagnostics or a positive frequency." << endl;
            ippl::Comm->abort();
        }

        if (lcfl <= 0.0) {
            msg << "Invalid --lcfl value " << lcfl
                << ". Use a positive deformation CFL coefficient." << endl;
            ippl::Comm->abort();
        }

        if (final_time <= 0.0 && final_time != -1.0) {
            msg << "Invalid --final-time value " << final_time
                << ". Use a positive physical time, or omit the option." << endl;
            ippl::Comm->abort();
        }

        if (pipeline_trace_freq <= 0) {
            msg << "Invalid --pipeline-trace-freq value " << pipeline_trace_freq
                << ". Use a positive frequency." << endl;
            ippl::Comm->abort();
        }

        Vector_t<double, Dim> rmin = alvine::domainMinForTestCase<double, Dim>(test_case);
        Vector_t<double, Dim> rmax = alvine::domainMaxForTestCase<double, Dim>(test_case);
        Vector_t<double, Dim> origin = rmin;

        msg << " Grid size: " << nr
            << " No. of particles: " << np
            << " No. of smoke steps: " << nt
            << " dt: " << dt
            << " Method: " << method
            << " Test case: " << test_case
            << " Spectral filter: " << spectral_filter
            << " Hou-Li alpha: " << hou_li_alpha
            << " Hou-Li exponent: " << hou_li_exponent
            << " viscosity: " << viscosity
            << " Remesh frequency: " << remesh_freq
            << " Diagnostics frequency: " << diagnostics_freq
            << " LCFL: " << lcfl
            << " Adaptive LCFL: " << (adaptive_lcfl ? "true" : "false")
            << " Final time: " << final_time
            << " RHS consistency time: " << rhs_consistency_time
            << " Remesh spectrum dump: " << (remesh_spectrum_dump ? "true" : "false")
            << " Pipeline trace: " << (pipeline_trace ? "true" : "false")
            << " Pipeline trace frequency: " << pipeline_trace_freq
            << " Time integrator: " << time_integrator << endl;
        if (time_integrator == "euler") {
            msg << " Euler pipeline: scatter -> spectral velocity/gradients/Laplacian -> "
                   "gather at current positions -> simultaneous explicit particle update. "
                   "Viscosity is explicit; LCFL alone does not enforce diffusion stability."
                << endl;
        }

        VortexInFourier3DManager<T> manager(nt, nr, np, solver, dump_freq, dt, method,
                                            spectral_filter, viscosity, time_integrator,
                                            rmin, rmax, origin, remesh_freq,
                                            diagnostics_freq);
        manager.setHouLiFilterParameters(hou_li_alpha, hou_li_exponent);
        manager.setRHSConsistencyTime(rhs_consistency_time);
        manager.setSpectrumDump(remesh_spectrum_dump);
        manager.setPipelineTrace(pipeline_trace, pipeline_trace_freq);
        manager.setLCFL(lcfl);
        manager.setAdaptiveLCFL(adaptive_lcfl);
        manager.setFinalTime(final_time);
        try {
            manager.setSnapshotTimes(snapshot_times);
        } catch (const std::invalid_argument& error) {
            msg << error.what() << endl;
            ippl::Comm->abort();
        }
        manager.pre_run();
        manager.run(manager.getNt());

        IpplTimings::stopTimer(mainTimer);
        IpplTimings::print();
        IpplTimings::print(std::string("timing_vif3d.dat"));
    }
    ippl::finalize();
    return 0;
}
