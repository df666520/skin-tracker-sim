function sceneCalibrationBridge(directory)
% Adapter only. Original solver local functions are appended byte-for-text
% from runJointHandeyeCase.m; original comparison/selection functions are copied.
folders={'compared_method','KR300_joint_handeye_simulation','KR300_method_comparison', ...
    'KR300_method_comparison/KR300_lambda_strategy_validation_v6', ...
    'KR300_HTM_simulation_full/POE2DH','compared_method_pose_selection', ...
    'compared_method_pose_selection/KR300_Literature_Comparison'};
for k=1:numel(folders),addpath(fullfile(directory,'source',folders{k}));end
request=jsondecode(fileread(fullfile(directory,'request.json')));s=request.settings;
d=load(fullfile(directory,'dataset.mat'));output=struct('status','running','rows',{{}});
cfg=makeDefaultJointHandeyeConfig();cfg.verbose=false;cfg.checkJacobian=false;
cfg.maxIterations=s.iterations;cfg.characteristicLength=s.characteristic_length_mm;
writeProgress(directory,0,numel(request.jobs),'Initializing AX=YB with candidate measurements');
[X0,Y0]=estimateNominalAXYB(d.Acal,d.Bcal_meas);
Jpool=zeros(6,30,size(d.qCal,1));
for k=1:size(d.qCal,1)
    [~,Jpool(:,:,k)]=buildOneSampleMinimalRevolute(d.qCal(k,:),d.xi_nom,LogSE3_vw(X0),d.M_fixed,Y0);
end
selections=struct();fits=cell(numel(request.jobs),1);
for job=1:numel(request.jobs)
    spec=request.jobs(job);method=string(spec.method);choice=string(spec.selection);
    row=struct('method',method,'selection',choice,'status','failed','error','');
    writeProgress(directory,job-1,numel(request.jobs),char(method+" / "+choice));
    try
        if ~isfield(selections,choice)
            selections.(choice)=sceneSelect(Jpool,s,choice);
        end
        selection=selections.(choice);ids=selection.selectedIndices;
        q=d.qCal(ids,:);B=d.Bcal_meas(:,:,ids);xi=d.xi_nom;X=X0;Y=Y0;history=struct();fit=struct();
        started=tic;
        switch method
            case "uncalibrated"
                X=d.X_nom;Y=d.Y_nom;
            case "handeye_only"
                % M1 in compared_method/runComparedMethods: closed-form AX=YB,
                % then no nonlinear kinematic optimization.
            case {"handeye_then_kinematics","poe_joint"}
                cfg.solver.mode="joint_minimal_revolute";
                if method=="handeye_then_kinematics",cfg.solver.mode="kinematic_minimal_revolute";end
                [xi,xlog,Y,history]=solveCalibrationByMode(q,B,xi,LogSE3_vw(X0),d.M_fixed,Y0,cfg);
                X=ExpSE3_vw(xlog);
            case "mdh_pose_icoa"
                % Verify the source PoE->MDH conversion on this scene, including
                % non-default flange orientation. Never silently use another robot.
                h=convertNominalPoEToExtendedDH(d.xi_nom,d.M_fixed);
                [C,~,~]=batchMDHSensorPoses(zeros(1,30),[q;zeros(1,6)],h,X0);
                correction=(C(:,:,end)/X0)\d.M_fixed;
                nominalDH=pagemtimes(pagemtimes(inv(Y0),C(:,:,1:end-1)),X0\(correction*X0));
                nominalPoE=generateMeasurements(q,d.xi_nom,d.M_fixed,X0,Y0);
                assert(max(abs(nominalDH-nominalPoE),[],'all')<1e-6,'Nominal MDH and scene PoE do not agree');
                r=struct('model',struct('xi_nom',d.xi_nom),'M_fixed',d.M_fixed,'qCal',q,'qVal',d.qVal, ...
                    'Bcal_meas',B,'Bval_true',d.Bval_true,'cfg',cfg,'X_initial',X0,'Y_used',Y0, ...
                    'X_true',d.X_true,'Y_true',d.Y_true,'xi_true',d.xi_true,'seed',s.seed);
                fit=runPoseICOACase(r,Mode="pose_fixed_y",Population=s.icoa_population,Iterations=s.icoa_iterations);
                X=fit.X_est;Y=fit.Y_est;
            otherwise,error('Unsupported calibration method: %s',method);
        end
        row.fit_seconds=toc(started);
        if method=="mdh_pose_icoa"
            prediction=fit.eval.Bpred;row.Q_est=fit.Q_est;row.htmModel=fit.htmModel;
            row.stop_reason='ICOA iteration budget';row.parameters=30;row.rank=[];
        else
            prediction=generateMeasurements(d.qVal,xi,d.M_fixed,X,Y);
            row.xi_est=xi;row.M_fixed=d.M_fixed;
            row.rank=[];row.parameters=0;row.stop_reason='closed_form_or_baseline';
            if isfield(history,'finalRank')
                row.rank=history.finalRank;row.parameters=history.numParameters;
                if strlength(string(history.stopReason))==0,row.stop_reason='iteration_budget';else,row.stop_reason=history.stopReason;end
            end
        end
        pointError=reshape(vecnorm(d.Bval_true(1:3,4,:)-prediction(1:3,4,:),2,1),[],1);
        rotationError=zeros(size(pointError));
        for k=1:numel(pointError)
            rotationError(k)=rotationAngleDeg(d.Bval_true(1:3,1:3,k)*prediction(1:3,1:3,k)');
        end
        assert(all(isfinite(pointError))&&all(isfinite(rotationError)),'Nonfinite validation prediction');
        row.mean_position_mm=mean(pointError);row.rms_position_mm=sqrt(mean(pointError.^2));
        row.max_position_mm=max(pointError);row.rms_rotation_deg=sqrt(mean(rotationError.^2));
        row.max_rotation_deg=max(rotationError);row.position_errors_mm=pointError;
        row.rotation_errors_deg=rotationError;row.X_est=X;row.Y_est=Y;
        row.selected_ids=ids;row.selection_diagnostics=selection;
        row.identifiability='not_checked';
        if ~isempty(row.rank)
            row.identifiability='full_rank';
            if row.rank<row.parameters,row.identifiability='rank_deficient';end
        end
        row.status='complete';row.X_error=inv(d.X_true)*X;row.Y_error=inv(d.Y_true)*Y;
        fits{job}=struct('history',history,'fit',fit,'prediction',prediction,'selection',selection);
    catch errorDetail
        row.error=getReport(errorDetail,'basic','hyperlinks','off');
        fprintf(2,'Method failed: %s\n',row.error);
    end
    output.rows{end+1}=row;
    writeSceneJSON(fullfile(directory,'result.json'),output);
    save(fullfile(directory,'fit_details.mat'),'fits','X0','Y0','Jpool','cfg');
    writeProgress(directory,job,numel(request.jobs),char(method+" / "+choice+" "+string(row.status)));
end
output.status='complete';
if any(cellfun(@(r)strcmp(r.status,'failed'),output.rows)),output.status='completed_with_failures';end
writeSceneJSON(fullfile(directory,'result.json'),output);
end

function selection=sceneSelect(J,s,mode)
weight="length";key=mode;
if mode=="conditional_unweighted",weight="identity";key="conditional";end
external=any(mode==["mitchell","jia"]);
if external,key="random";end
selection=selectWeakSpectrumPoseSet(J,s.selected,Mode=key,Weighting=weight, ...
    CharacteristicLength=s.characteristic_length_mm,MaxPasses=s.exchange_passes, ...
    MinRetainedDGeomMean=s.d_retention,ConditionalLambda=s.conditional_lambda,RandomSeed=s.seed);
if external
    Jbar=pagemtimes(diag([ones(1,3)/s.characteristic_length_mm,ones(1,3)]),J).*reshape(selection.columnScale,1,[],1);
    started=tic;
    if mode=="mitchell"
        r=mitchellPoseDesign(Jbar,s.selected,Seed=s.seed);ids=r.selected;
    else
        r=jiaPoseDesign(Jbar,s.selected,s.seed,struct('maxPasses',s.exchange_passes));ids=r.discrete.indices;
    end
    selection.external=r;selection.selectedIndices=ids;selection.mode=mode;
    selection.criterion=mode;selection.initialIndices=[];
    selection.numAcceptedExchanges=NaN;selection.numDOptExchanges=NaN;selection.numWeakExchanges=NaN;
    selection.selectionTime_sec=selection.selectionTime_sec+toc(started);
    H=sum(pagemtimes(Jbar(:,:,ids),'transpose',Jbar(:,:,ids),'none'),3);
    eigenvalues=sort(max(real(eig((H+H')/2)),0));
    selection.informationMatrix=H;selection.eigenvalues=eigenvalues;
    selection.minEigenvalue=eigenvalues(1);selection.maxEigenvalue=eigenvalues(end);
    selection.minSingularValue=sqrt(eigenvalues(1));selection.maxSingularValue=sqrt(eigenvalues(end));
    selection.informationRank=sum(eigenvalues>1e-10*max(eigenvalues(end),eps));
    selection.jacobianCondition=Inf;
    if selection.informationRank==numel(eigenvalues),selection.jacobianCondition=sqrt(eigenvalues(end)/eigenvalues(1));end
    selection.weakScore=eigenvalues(1);
    selection.dScore=sum(log(eigenvalues+selection.epsilon))/numel(eigenvalues);
    selection.dRetentionRatio=NaN;
end
end

function writeProgress(directory,finished,total,message)
writeSceneJSON(fullfile(directory,'progress.json'),struct('finished',finished,'total',total,'message',message));
fprintf('%d/%d %s\n',finished,total,message);
end

function writeSceneJSON(path,value)
temporary=[path '.tmp'];f=fopen(temporary,'w','n','UTF-8');
assert(f>=0,'Cannot write result');
fprintf(f,'%s',jsonencode(value));fclose(f);movefile(temporary,path,'f');
end
