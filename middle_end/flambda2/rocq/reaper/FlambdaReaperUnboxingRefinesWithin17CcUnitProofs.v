(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The relation of the two runs of the traversal over the first rebuild
   (FlambdaReaperUnboxingRefinesWithin17CcSimProofs.v) at the level of the
   unit. Nothing here needs review.

   The parts of FlambdaReaperUnboxingRefinesWithin10SimProofs.v that read
   the plain rebuild or the code deps related by renaming, copied over
   [rebuild_expr_cc] and FlambdaReaperUnboxingRefinesWithin16SimProofs.cds_le:
   the delayed deps, which read of a code dep its [my_closure] and its
   witnesses only, which [cd_le] relates as renaming does
   ([step_resolve_le]); the end of the unit ([step_body_end_cc]); the
   first rebuild of a term of the class, of the class
   ([rebuilt_plain_cc]); the bindings rebuilt ([rbind_cc_pvs],
   [rbind_cc_code_ids], [rbind_cc_symbols]). The code deps of the two
   runs give code as many results where the code keeps every result
   ([prepare_fold_code_return], [rebuild_code_cc_results]). So
   [cc_unit_facts]: where the code of the unit keeps its calling
   convention or has its last parameters deleted and its results kept,
   and the calls of code that changes give the first arguments, the facts
   of the first rebuilt unit, renamed, are those of the unit up to
   poison. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaBindersSpec
  FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin15SimProofs
  FlambdaReaperUnboxingRefinesWithin16SimProofs
  FlambdaReaperUnboxingRefinesWithin17CcSimProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin4Proofs.
Import ListNotations.

(* ======================================================================== *)
(* The delayed deps                                                         *)
(* ======================================================================== *)

Section DelayedLe.

Variable sol : solution.
Variable AP : node -> Prop.
Variables cds1 cds : finite_map code_dep.

Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

Lemma cd_nodes_in_le (cd : code_dep) (k : positive) :
  all_below k (cd_nodes cd) ->
  below k (cd_my_closure cd) ∧ below k (cd_known_arity_call_witness cd)
  ∧ (∀ w, w ∈ cd_unknown_arity_call_witnesses cd -> below k w).
Proof.
  intros H. unfold cd_nodes in H.
  rewrite all_below_app, all_below_cons, all_below_app, !all_below_cons in H.
  destruct H as (_ & Hm & _ & _ & Hk & Hu). split; [ exact Hm | ].
  split; [ exact Hk | exact Hu ].
Qed.

Lemma step_apply_dep_facts_le (r : list (node * node)) (k : positive)
    (d1 : apply_dep) (g : fact) :
  keys_made r -> cds_le r k cds1 cds -> all_below k (ad_nodes d1) ->
  code_ok cds1 cds (ad_apply_code_id d1) ->
  g ∈ apply_dep_facts cds1 d1 ->
  rename_fact r g ∈ apply_dep_facts cds (rename_ad r d1)
  ∧ all_below k (fact_nodes g).
Proof.
  intros Hk Hcds Hb Hok Hg. unfold apply_dep_facts in Hg |- *.
  cbn [rename_ad ad_apply_code_id ad_function_containing_apply_expr
       ad_apply_closure ad_apply_call_witness].
  assert (Bc : below k (ad_apply_closure d1)) by (apply Hb; left; reflexivity).
  assert (Bw : below k (ad_apply_call_witness d1))
    by (apply Hb; right; left; reflexivity).
  destruct (lookup (ad_apply_code_id d1) cds1) as [cd1 | ] eqn:L1.
  - destruct (Hcds _ _ L1) as [(cd & L0 & Hle) B]. rewrite L0.
    destruct Hle as (_ & Hm & _ & _ & Hkw & _). rewrite <- Hm, <- Hkw.
    destruct (cd_nodes_in_le cd1 k B) as (Bm & Bk & _).
    destruct Hg as [<- | [<- | []]]; (split;
      [ rewrite rename_alias_for_caller by exact Hk; cbn; auto
      | apply below_alias_for_caller; assumption ]).
  - rewrite (Hok L1).
    destruct (ad_function_containing_apply_expr d1) as [id | ];
      destruct Hg as [<- | [<- | []]]; (split;
        [ cbn [rename_fact map_fact];
          rewrite ?renamed_code_id' by exact Hk; cbn; auto
        | intros n Hn; cbn in Hn;
          repeat match goal with
                 | H : _ ∨ _ |- _ => destruct H as [H | H]
                 | H : False |- _ => destruct H
                 end; subst; first [ assumption | exact I ] ]).
Qed.

Lemma step_closure_dep_le (r0 : list (node * node)) (k0 : positive)
    (r : list (node * node)) (b1 b : acc) (d1 d : closure_dep) :
  sim r b1 b -> ext r0 r k0 -> (k0 <= acc_next b1)%positive ->
  cds_le r (acc_next b1) cds1 cds -> cld_rel cds1 cds r0 k0 d1 d ->
  ∃ r', stepped r b1 r' (add_closure_dep cds1 d1 b1)
          (add_closure_dep cds d b).
Proof.
  intros Hs He Hk Hcds (Bc & Hok & <-).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hkeys.
  assert (Rc : renamed r (cld_let_bound_name_of_the_closure d1)
               = renamed r0 (cld_let_bound_name_of_the_closure d1))
    by exact (He _ Bc).
  assert (Bc' : below (acc_next b1) (cld_let_bound_name_of_the_closure d1))
    by exact (below_mono _ _ _ Hk Bc).
  unfold add_closure_dep. cbn [rename_cld cld_let_bound_name_of_the_closure
                               cld_closure_code_id].
  set (c1 := cld_let_bound_name_of_the_closure d1) in *.
  set (id := cld_closure_code_id d1) in *.
  destruct (lookup id cds1) as [cd1 | ] eqn:L1.
  - destruct (Hcds _ _ L1) as [(cd & L0 & Hle) B]. rewrite L0.
    destruct Hle as (_ & Hm & _ & _ & Hkw & Hu).
    rewrite <- Hm, <- Hkw, <- Hu.
    destruct (cd_nodes_in_le cd1 _ B) as (Bm & Bk & Bu).
    exists r. apply stepped_same; [ | cbn; lia ].
    apply sim_add_in; [ exact Hs | ]. intros g Hg.
    destruct Hg as [<- | [<- | Hg]].
    + split; [ left; cbn [rename_fact map_fact];
               rewrite renamed_code_id', Rc by exact Hkeys; reflexivity | ].
      intros n Hn. cbn in Hn.
      destruct Hn as [<- | [<- | [<- | []]]]; first [ exact I | assumption ].
    + split; [ right; left; cbn [rename_fact map_fact]; rewrite Rc;
               reflexivity | ].
      intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]]; assumption.
    + destruct (cd_unknown_arity_call_witnesses cd1) as [ | w ws] eqn:Eu;
        [ destruct Hg | ].
      destruct Hg as [<- | []]. split.
      * right. right. left. cbn [rename_fact map_fact map]. rewrite Rc.
        reflexivity.
      * intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
          [ assumption | apply Bu; left; reflexivity ].
  - rewrite (Hok L1).
    destruct (fresh b1) as [w1 c1'] eqn:F1, (fresh b) as [w c] eqn:F0.
    destruct (step_fresh sol AP cds1 cds r b1 b c1' c w1 w Hs F1 F0)
      as (r1 & (Hs1 & He1 & Hk1) & Hw & Bw).
    pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys1.
    assert (Rc1 : renamed r1 c1 = renamed r0 c1)
      by (rewrite (He1 _ Bc'); exact Rc).
    assert (Bc1 : below (acc_next c1') c1) by exact (below_mono _ _ _ Hk1 Bc').
    exists r1. split; [ | split; [ exact He1 | cbn; exact Hk1 ] ].
    apply sim_add_in; [ exact Hs1 | ]. intros g Hg.
    destruct Hg as [<- | [<- | [<- | [<- | []]]]]; (split;
      [ cbn [rename_fact map_fact]; rewrite ?Hw, ?Rc1; cbn; auto
      | intros n Hn; cbn in Hn;
        repeat match goal with
               | H : _ ∨ _ |- _ => destruct H as [H | H]
               | H : False |- _ => destruct H
               end; subst; assumption ]).
Qed.

Lemma step_resolve_le (r : list (node * node)) (a1 a : acc)
    (syms : list symbol) :
  sim r a1 a -> cds_le r (acc_next a1) cds1 cds ->
  ∃ r', stepped r a1 r' (resolve_delayed_deps syms a1)
          (resolve_delayed_deps syms a).
Proof.
  intros Hs Hcds. unfold resolve_delayed_deps.
  rewrite (sim_cds1 _ _ _ _ _ _ _ Hs), (sim_cds _ _ _ _ _ _ _ Hs).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hkeys.
  set (b1 := add_facts (flat_map (apply_dep_facts cds1) (acc_apply_deps a1))
               a1).
  set (b := add_facts (flat_map (apply_dep_facts cds) (acc_apply_deps a)) a).
  assert (Hs1 : sim r b1 b).
  { apply sim_add_in; [ exact Hs | ]. intros g Hg.
    apply in_flat_map in Hg as (d1 & Hd1 & Hg).
    destruct (sim_ads _ _ _ _ _ _ _ Hs d1 Hd1) as (Bd & Ok & Hin).
    destruct (step_apply_dep_facts_le r (acc_next a1) d1 g Hkeys Hcds Bd Ok Hg)
      as [H1 H2].
    split; [ | exact H2 ].
    apply in_flat_map. exists (rename_ad r d1). split; [ exact Hin | exact H1 ].
  }
  destruct (step_fold_subrel sol AP cds1 cds
              (fun r' b1' => ext r r' (acc_next a1)
                             ∧ (acc_next a1 <= acc_next b1')%positive
                             ∧ cds_le r' (acc_next b1') cds1 cds)
              (cld_rel cds1 cds r (acc_next a1))
              (fun a d => add_closure_dep cds1 d a)
              (fun a d => add_closure_dep cds d a)
              (acc_closure_deps b1) (acc_closure_deps b)
              (sim_cls _ _ _ _ _ _ _ Hs1)) with (r := r) (a1 := b1) (a := b)
    as (r1 & (Hs2 & He2 & Hk2)).
  - intros r0 c1 r' c1' c' (H1 & H2 & H3) (_ & He & Hk).
    split; [ exact (ext_trans _ _ _ _ _ H2 H1 He) | split; [ lia | ] ].
    exact (cds_le_ext _ _ _ _ _ _ He Hk H3).
  - intros d1 d r0 c1 c _ Hd (H1 & H2 & H3) Hsc.
    exact (step_closure_dep_le r (acc_next a1) r0 c1 c d1 d Hsc H1 H2 H3 Hd).
  - intros d a' _. apply grows_add_closure_dep.
  - split; [ apply ext_refl | split; [ cbn; lia | exact Hcds ] ].
  - exact Hs1.
  - set (c1 := List.fold_left _ (acc_closure_deps b1) b1) in *.
    set (c := List.fold_left _ (acc_closure_deps b) b) in *.
    exists r1. split; [ | split; [ exact He2 | cbn; cbn in Hk2; lia ] ].
    pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys2.
    apply sim_add_in; [ exact Hs2 | ]. intros g Hg.
    apply in_map_iff in Hg as (s & <- & Hin). split.
    + cbn [rename_fact map_fact]. rewrite renamed_not_made
        by (exact Hkeys2 || discriminate).
      apply (in_map (fun s => Fact_any_source (Node_symbol s))).
      apply among_In. apply among_In in Hin.
      rewrite among_without in Hin |- *. apply andb_true_iff in Hin as [H1 H2].
      rewrite H2, andb_true_r. rewrite among_dedup in H1 |- *.
      apply among_In. apply (sim_syms _ _ _ _ _ _ _ Hs2).
      apply among_In. exact H1.
    + intros n [<- | []]. exact I.
Qed.

End DelayedLe.
(* The traversal of the term after the code, and the end of the unit. *)
Lemma step_body_end_cc (F : facts) (sol : solution) (pdc : bool)
    (pres : should_preserve_direct_calls) (ucids prepared : list code_id)
    (ff : positive) (cc : node -> bool) (cdeps : finite_map code_dep)
    (codes : finite_map code_metadata) (cds1 cds : finite_map code_dep)
    (Lfin : list fact)
    (AP : node -> Prop) (args_cond : apply_expr -> bool)
    (Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
              s_has_usage sol x = true -> s_has_usage sol s = true)
    (Hcode : ∀ id, apply_code_ok sol prepared id = true ->
               code_ok cds1 cds id)
    (Hargs : ∀ en ap,
       apply_calling_convention_change F sol cc cdeps ucids codes ap
       = Not_changing_calling_convention ->
       args_cond ap = true ->
       Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap))
    (Hchanged : ∀ en ap pds rds,
       apply_calling_convention_change F sol cc cdeps ucids codes ap
       = Changing_calling_convention pds rds ->
       args_cond ap = true ->
       forallb is_kept rds = true
       ∧ length (unarize (arity_of_decisions rds))
         = length (unarize (ap_return_arity ap))
       ∧ Forall2 (arg_le AP) (changed_args sol en ap pds)
           (firstn (length (changed_args sol en ap pds)) (ap_args ap)))
    (env1 env : traverse_env) (body : expr) (en : rebuild_env)
    (r : list (node * node)) (b1 b : acc) (syms : list symbol)
    (ke kr : continuation) :
  plain_expr body = true -> env_projections en = [] -> rconts en = [] ->
  plain_rebuild_expr F sol pdc pres ucids prepared [] body = true ->
  calls_ok args_cond body = true ->
  sim sol AP cds1 cds r b1 b -> cds_le r (acc_next b1) cds1 cds ->
  ext [] r 3 -> (3 <= acc_next b1)%positive ->
  tconts env1 = [(ke, [Node_made 2]); (kr, [Node_made 1])] ->
  tconts env = [(ke, [Node_made 2]); (kr, [Node_made 1])] ->
  env_current_code_id env1 = env_current_code_id env ->
  envs_ok pres ucids env1 env ->
  Lfin = acc_facts (unit_end syms (traverse env body b)) ->
  ∃ r', sim sol AP cds1 cds r'
          (unit_end syms
             (traverse env1
                (rebuild_expr_cc F sol cc cdeps pdc ucids codes ff None en
                   body) b1))
          (unit_end syms (traverse env body b)).
Proof.
  intros Hb Hpr Hen Hplr Hco Hs Hcds He Hk E1 E0 Ec Henvs ->.
  destruct Henvs as (Ep & Ep' & Es & Eu & Eu').
  destruct (proj1 (step_traverse_cc F sol pdc pres ucids prepared ff cc
                     cdeps codes cds1 cds _ AP args_cond Hacc Hcode Hargs
                     Hchanged) body Hb en env1 env r b1 b
                Hpr) as (r1 & S1).
  - rewrite Hen. exact Hplr.
  - exact Hs.
  - constructor; [ | exact Ec | exact Ep | exact Es | exact Eu ].
    intros c _. rewrite Hen, E1, E0. cbn [lookup].
    destruct (Pos.eqb c ke); [ | destruct (Pos.eqb c kr) ];
      [ | | reflexivity ];
      (split; [ cbn; rewrite renamed_start by (exact He || (cbn; lia));
                reflexivity
              | intros n [<- | []]; cbn; lia ]).
  - exact Ep'.
  - exact Eu'.
  - apply grows_facts, grows_unit_end.
  - exact Hco.
  - destruct S1 as (Hs1 & He1 & Hk1).
    assert (He' : ext [] r1 3) by exact (ext_trans _ _ _ _ _ Hk He He1).
    assert (Hs2 : sim sol AP cds1 cds r1
                    (add_fact (Fact_any_usage (Node_made 1))
                       (traverse env1 (rebuild_expr_cc F sol cc cdeps pdc ucids
                                         codes ff None en body) b1))
                    (add_fact (Fact_any_usage (Node_made 1))
                       (traverse env body b))).
    { apply sim_add_in; [ exact Hs1 | ]. intros g [<- | []].
      split; [ left; cbn [rename_fact map_fact];
               rewrite renamed_start by (exact He' || (cbn; lia));
               reflexivity | ].
      intros n [<- | []]. cbn. lia. }
    destruct (step_resolve_le sol AP cds1 cds r1 _ _ syms Hs2)
      as (r2 & (Hs3 & _)).
    + exact (cds_le_ext _ _ _ _ _ _ He1 Hk1 Hcds).
    + exists r2. exact Hs3.
Qed.
Section RebuiltCc.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable ucids : list code_id.
Variable ff : positive.
Variable cc : node -> bool.
Variable cdeps : finite_map code_dep.
Variable codes : finite_map code_metadata.

Local Abbreviation rb := (rebuild_expr_cc F sol cc cdeps pdc ucids codes ff
  None).
Local Abbreviation rh := (rebuild_handler_cc F sol cc cdeps pdc ucids codes ff
  None).

Lemma rebuild_let_other_rc (en : rebuild_env) (x : variable)
    (kind : flambda_kind) (d : named) (body : expr) :
  env_projections en = [] ->
  (∀ slot decls vs, d <> Closure_of_set slot decls vs) ->
  (∀ id vs, d <> Set_of_closures id vs) ->
  rb en (Let x kind d body)
  = if is_dead_var sol x kind then Invalid
    else if is_var_used sol x kind
    then Let x kind (rebuild_named sol en x d)
           (rb (bind_variables en [(x, kind)]) body)
    else rb (bind_variables en [(x, kind)]) body.
Proof.
  intros Hpr Hc Hs. cbn [rebuild_expr_cc].
  assert (Hnp : is_pending_projection en x d = false)
    by (unfold is_pending_projection; rewrite Hpr; destruct d; reflexivity).
  rewrite Hnp. destruct d; try reflexivity;
    [ exfalso; eapply Hs; reflexivity | exfalso; eapply Hc; reflexivity ].
Qed.

Lemma rebuild_let_closure_rc (en : rebuild_env) (x : variable)
    (kind : flambda_kind) (slot f : function_slot) (id : code_id)
    (vs : list (value_slot * simple)) (body : expr) :
  env_projections en = [] ->
  rb en (Let x kind (Closure_of_set slot [(f, id)] vs) body)
  = if is_dead_var sol x kind then Invalid
    else if is_var_used sol x kind
    then Let x kind
           (rebuild_set sol en (set_closure_nodes F (Node_variable x))
              (Closure_of_set slot [(f, id)] vs))
           (rb (bind_variables en [(x, kind)]) body)
    else rb (bind_variables en [(x, kind)]) body.
Proof.
  intros Hpr. cbn [rebuild_expr_cc].
  assert (Hnp : is_pending_projection en x
                  (Closure_of_set slot [(f, id)] vs) = false)
    by (unfold is_pending_projection; rewrite Hpr; reflexivity).
  rewrite Hnp, projections_one. cbn [existsb]. rewrite !orb_false_r.
  reflexivity.
Qed.

(* The first rebuild of a term of the class is of the class, and projects
   no value slot that the term does not. *)
Lemma rebuilt_plain_cc :
  (∀ e, plain_expr e = true -> ∀ en, env_projections en = [] ->
     plain_expr (rb en e) = true
     ∧ incl (projected_value_slots (rb en e)) (projected_value_slots e))
  ∧ (∀ h, plain_handler h = true -> ∀ en dead_check mask,
       env_projections en = [] ->
       plain_handler (rh en dead_check mask h) = true
       ∧ incl (handler_projected_value_slots (rh en dead_check mask h))
           (handler_projected_value_slots h)).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> ∀ en, env_projections en = [] ->
              plain_expr (rb en e) = true
              ∧ incl (projected_value_slots (rb en e))
                  (projected_value_slots e))
           (fun h => plain_handler h = true -> ∀ en dead_check mask,
              env_projections en = [] ->
              plain_handler (rh en dead_check mask h) = true
              ∧ incl (handler_projected_value_slots (rh en dead_check mask h))
                  (handler_projected_value_slots h))).
  - intros x kind d body IH Hp en Hpr. cbn [plain_expr] in Hp.
    apply andb_true_iff in Hp as [Hn Hb].
    destruct (IH Hb (bind_variables en [(x, kind)]) eq_refl) as [P1 P2].
    assert (Pb : incl (projected_value_slots
                         (rb (bind_variables en [(x, kind)]) body))
                   (projected_value_slots (Let x kind d body))).
    { cbn [projected_value_slots]. intros w Hw. apply in_or_app. right.
      exact (P2 w Hw). }
    destruct (named_cases kind d Hn)
      as [(slot & f & id & vs & -> & Hvn) | (Hnc & Hns)].
    + rewrite (rebuild_let_closure_rc en x kind slot f id vs body Hpr).
      destruct (is_dead_var sol x kind); [ split; [ reflexivity | ] | ].
      { intros w []. }
      destruct (is_var_used sol x kind); [ | exact (conj P1 Pb) ].
      cbn [plain_expr projected_value_slots rebuild_set
           projected_value_slots_of_named plain_named].
      rewrite Hvn, P1. split; [ reflexivity | exact Pb ].
    + rewrite (rebuild_let_other_rc en x kind d body Hpr Hnc Hns).
      destruct (is_dead_var sol x kind); [ split; [ reflexivity | ] | ].
      { intros w []. }
      destruct (is_var_used sol x kind); [ | exact (conj P1 Pb) ].
      destruct (plain_named_rebuild sol en x kind d Hnc) as [N1 N2].
      cbn [plain_expr projected_value_slots]. rewrite N1, Hn, P1, N2.
      split; [ reflexivity | ].
      intros w Hw. apply in_app_or in Hw as [Hw | Hw];
        [ apply in_or_app; left; exact Hw
        | apply in_or_app; right; apply P2; exact Hw ].
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp en Hpr. cbn [plain_expr] in Hp.
    apply andb_true_iff in Hp as [Hh Hb].
    cbn [rebuild_expr_cc].
    set (mask := handler_mask sol (handler_is_exn_handler h) h).
    destruct (IH Hb (bind_continuations en [(k, mask)]) eq_refl) as [P1 P2].
    destruct (IHh Hh en true mask Hpr) as [Q1 Q2].
    destruct (among _ _).
    + cbn [plain_expr projected_value_slots].
      split; [ apply andb_true_iff; split; [ exact Q1 | exact P1 ] | ].
      intros w Hw. apply in_app_or in Hw as [Hw | Hw]; apply in_or_app;
        [ left; exact (Q2 w Hw) | right; exact (P2 w Hw) ].
    + split; [ exact P1 | ]. intros w Hw. cbn [projected_value_slots].
      apply in_or_app. right. exact (P2 w Hw).
  - intros handlers body IHh IH Hp en Hpr. cbn [plain_expr] in Hp.
    apply andb_true_iff in Hp as [Hhs Hb]. rewrite forallb_forall in Hhs.
    cbn [rebuild_expr_cc].
    set (en' := bind_continuations en _).
    destruct (IH Hb en' eq_refl) as [P1 P2].
    assert (Hh : ∀ k h, (k, h) ∈ handlers ->
               plain_handler (rh en' false (handler_mask sol false h) h) = true
               ∧ incl (handler_projected_value_slots
                         (rh en' false (handler_mask sol false h) h))
                   (handler_projected_value_slots h))
      by (intros k h Hin; exact (IHh k h Hin (Hhs (k, h) Hin) en' false _
                                   eq_refl)).
    cbn [plain_expr projected_value_slots].
    split.
    + apply andb_true_iff. split; [ | exact P1 ].
      apply forallb_forall. intros [k h1] Hin.
      apply in_map_iff in Hin as ([k' h] & Heq & Hin). injection Heq as <- <-.
      exact (proj1 (Hh k' h Hin)).
    + intros w Hw. apply in_app_or in Hw as [Hw | Hw];
        apply in_or_app; [ left | right; exact (P2 w Hw) ].
      apply in_flat_map in Hw as ([k h1] & Hin & Hw).
      apply in_map_iff in Hin as ([k' h] & Heq & Hin). injection Heq as <- <-.
      apply in_flat_map. exists (k', h). split; [ exact Hin | ].
      exact (proj2 (Hh k' h Hin) w Hw).
  - intros ap _ en _. cbn [rebuild_expr_cc]. unfold rebuild_apply_cc.
    destruct (apply_calling_convention_change _ _ _ _ _ _ ap).
    + unfold rebuild_apply.
      destruct (_ || _); [ split; [ reflexivity | intros w [] ] | ].
      destruct (plain_make_apply_wrapper ff en
                  {| ap_callee := ap_callee ap;
                     ap_call_kind := rewrite_call_kind F sol pdc ucids ap;
                     ap_args := rebuild_arguments F sol en ap;
                     ap_continuation := ap_continuation ap;
                     ap_exn_continuation := ap_exn_continuation ap;
                     ap_exn_extra_args := rebuild_exn_extra_args sol en ap;
                     ap_args_arity := ap_args_arity ap;
                     ap_return_arity := ap_return_arity ap |}) as [H1 H2].
      rewrite H2. split; [ exact H1 | intros w [] ].
    + destruct (_ || _); [ split; [ reflexivity | intros w [] ] | ].
      unfold make_apply_wrapper_cc. cbv zeta.
      destruct (forallb _ _);
        (split; [ reflexivity | intros w Hw; cbn in Hw; destruct Hw ]).
  - intros ac _ en _. cbn [rebuild_expr_cc]. unfold rebuild_apply_cont.
    destruct (rewrite_apply_cont sol en ac);
      (split; [ reflexivity | intros w [] ]).
  - intros s arms _ en _. cbn [rebuild_expr_cc]. unfold rebuild_switch.
    destruct (Keyed.is_empty _); (split; [ reflexivity | intros w [] ]).
  - intros _ en _. split; [ reflexivity | intros w [] ].
  - intros params md hb IH Hp en dc mask Hpr. cbn [plain_handler] in Hp.
    cbn [rebuild_handler_cc plain_handler handler_projected_value_slots].
    destruct (dc && existsb _ _).
    + split; [ reflexivity | intros w [] ].
    + exact (IH Hp (bind_variables en (with_kinds params (hm_params_kinds md)))
               eq_refl).
Qed.

End RebuiltCc.

(* ======================================================================== *)
(* The code deps of the preparation                                         *)
(* ======================================================================== *)

Lemma prepare_code_cd_return (id : code_id) (c : code) (a : acc) :
  ∃ cd, acc_code_deps (prepare_code id c a) = (id, cd) :: acc_code_deps a
        ∧ length (cd_return cd) = length (code_result_kinds c).
Proof.
  unfold prepare_code.
  pose proof (fresh_list_length (length (code_result_kinds c)) a) as Hl.
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs b1] eqn:E1.
  cbn [fst] in Hl.
  destruct (fresh b1) as [x b2] eqn:E2.
  destruct (fresh b2) as [m b3] eqn:E3.
  destruct (fresh_list (length (code_params_kinds c)) b3) as [ps b4] eqn:E4.
  destruct (create_known_arity_call_witness id ps rs x b4) as [k b5] eqn:E5.
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs x b5) as [us b6] eqn:E6.
  pose proof (keeps_fresh_list (length (code_result_kinds c)) a) as G1.
  rewrite E1 in G1.
  pose proof (keeps_fresh b1) as G2. rewrite E2 in G2.
  pose proof (keeps_fresh b2) as G3. rewrite E3 in G3.
  pose proof (keeps_fresh_list (length (code_params_kinds c)) b3) as G4.
  rewrite E4 in G4.
  pose proof (keeps_known_witness id ps rs x b4) as G5. rewrite E5 in G5.
  pose proof (keeps_unknown_witnesses id (code_is_tupled c)
                (code_params_arity c) ps rs x b5) as G6.
  rewrite E6 in G6. cbn [snd] in *.
  assert (K : keeps a b6)
    by (repeat (eapply keeps_trans; [ eassumption | ]); apply keeps_refl).
  destruct K as ((_ & _ & _ & _ & Hc & _) & _).
  eexists. split.
  - cbn [add_code_dep acc_code_deps]. f_equal.
    unfold add_fact, add_facts. cbn [acc_code_deps]. exact Hc.
  - cbn [cd_return]. exact Hl.
Qed.

Lemma prepare_fold_code_return (id : code_id) (cd : code_dep) :
  ∀ (bs : list static_binding) (a : acc),
    lookup id (acc_code_deps
                 (List.fold_left (fun a b => prepare_binding b a) bs a))
    = Some cd ->
    (∃ c, Bind_code id c ∈ bs
          ∧ length (cd_return cd) = length (code_result_kinds c))
    ∨ lookup id (acc_code_deps a) = Some cd.
Proof.
  induction bs as [ | b bs IH]; intros a H; [ right; exact H | ].
  cbn [List.fold_left] in H. destruct (IH _ H) as [(c & Hc & Hl) | Hl].
  - left. exists c. split; [ right; exact Hc | exact Hl ].
  - destruct b as [id' c' | id' | s const]; cbn [prepare_binding] in Hl;
      [ | right; exact Hl | right; exact Hl ].
    destruct (prepare_code_cd_return id' c' a) as (cd' & Ec & Hl').
    rewrite Ec, lookup_cons in Hl.
    destruct (Pos.eqb id id') eqn:E.
    + apply Pos.eqb_eq in E. subst id'. injection Hl as <-.
      left. exists c'. split; [ left; reflexivity | exact Hl' ].
    + right. exact Hl.
Qed.

Lemma nodup_code_bound (bs : list static_binding) (id : code_id)
    (c c' : code) :
  NoDup (flat_map code_ids_bound bs) ->
  Bind_code id c ∈ bs -> Bind_code id c' ∈ bs -> c = c'.
Proof.
  induction bs as [ | b bs IH]; intros Hnd Hc Hc'; [ destruct Hc | ].
  cbn [flat_map] in Hnd.
  assert (Hin : ∀ c0, Bind_code id c0 ∈ bs -> id ∈ flat_map code_ids_bound bs)
    by (intros c0 H; apply in_flat_map; exists (Bind_code id c0);
        split; [ exact H | left; reflexivity ]).
  destruct Hc as [Hb | Hc], Hc' as [Hb' | Hc'].
  - rewrite Hb in Hb'. injection Hb' as Heq. exact Heq.
  - subst b. cbn [code_ids_bound app] in Hnd.
    apply NoDup_cons_iff in Hnd as [Hn _].
    exfalso. exact (Hn (Hin c' Hc')).
  - subst b. cbn [code_ids_bound app] in Hnd.
    apply NoDup_cons_iff in Hnd as [Hn _]. exfalso. exact (Hn (Hin c Hc)).
  - apply (IH (NoDup_app_remove_l _ _ Hnd) Hc Hc').
Qed.

Lemma kept_kinds_all (l : list param_decision) :
  forallb is_kept l = true -> length (kept_kinds l) = length l.
Proof.
  induction l as [ | dd l IH]; [ reflexivity | ].
  cbn [forallb]. intros [Hd H]%andb_true_iff.
  destruct dd; [ | discriminate Hd ]. cbn. f_equal. exact (IH H).
Qed.

Section RbindCc.

Variable F : facts.
Variable sol : solution.
Variable cc : node -> bool.
Variable cdeps : finite_map code_dep.
Variable pdc : bool.
Variable ucids : list code_id.
Variable codes : finite_map code_metadata.
Variable ff : positive.

Local Abbreviation rbind := (rbind_cc F sol cc cdeps pdc ucids codes ff).

Lemma rebuild_code_cc_shape (id : code_id) (params : list variable)
    (mc : variable) (ret exn : continuation) (md : code_metadata)
    (body : expr) :
  ∃ (params1 : list variable) (md1 : code_metadata) (en1 : rebuild_env),
    env_projections en1 = []
    ∧ rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id
        (Code params mc ret exn md body)
      = Code params1 mc ret exn md1
          (if existsb (fun '(x, kind) => is_dead_var sol x kind)
                ((mc, Value)
                 :: with_kinds params (unarize (cm_params_arity md)))
           then Invalid
           else rebuild_expr_cc F sol cc cdeps pdc ucids codes ff None en1
                  body).
Proof.
  destruct (code_calling_convention_change sol cc cdeps ucids id md)
    as [ | pds rds] eqn:Hch.
  - eexists _, _, (bind_variables empty_env _).
    split; [ reflexivity | ]. cbn [rebuild_code_cc]. rewrite Hch.
    reflexivity.
  - eexists _, _,
      (bind_variables (bind_continuations empty_env [(ret, map is_kept rds)])
         _).
    split; [ reflexivity | ]. cbn [rebuild_code_cc]. rewrite Hch.
    reflexivity.
Qed.

Lemma rbind_cc_pvs (bs : list static_binding) :
  forallb plain_binding bs = true ->
  incl (flat_map binding_projected_value_slots (map rbind bs))
    (flat_map binding_projected_value_slots bs).
Proof.
  intros H w Hw. apply in_flat_map in Hw as (b1 & Hb1 & Hw).
  apply in_map_iff in Hb1 as (b & <- & Hb). apply in_flat_map.
  exists b. split; [ exact Hb | ]. rewrite forallb_forall in H.
  specialize (H b Hb). destruct b as [id c | id | s const];
    cbn [plain_binding] in H; cbn [rbind_cc] in Hw; try discriminate H;
    [ | exact Hw ].
  destruct (is_code_id_used sol id); [ | destruct Hw ].
  destruct c as [params mc ret exn md body].
  destruct (rebuild_code_cc_shape id params mc ret exn md body)
    as (params1 & md1 & en1 & Hen & E).
  cbn [binding_projected_value_slots] in Hw |- *. rewrite E in Hw.
  cbn [code_projected_value_slots code_body] in Hw, H |- *.
  revert Hw. destruct (existsb _ _); [ intros [] | intros Hw ].
  exact (proj2 (proj1 (rebuilt_plain_cc F sol pdc ucids ff cc cdeps codes)
                  body H en1 Hen) w Hw).
Qed.

Lemma rbind_cc_code_ids (bs : list static_binding) :
  flat_map all_code_ids_of_binding (map rbind bs)
  = flat_map all_code_ids_of_binding bs.
Proof.
  induction bs as [ | b bs IH]; [ reflexivity | ]. cbn [map flat_map].
  rewrite IH. f_equal.
  destruct b; cbn; try destruct (is_code_id_used sol _); reflexivity.
Qed.

Lemma rbind_cc_symbols (bs : list static_binding) :
  flat_map symbols_of_binding (map rbind bs) = flat_map symbols_of_binding bs.
Proof.
  induction bs as [ | b bs IH]; [ reflexivity | ]. cbn [map flat_map].
  rewrite IH. f_equal.
  destruct b; cbn; try destruct (is_code_id_used sol _); reflexivity.
Qed.

Lemma rbind_cc_no_symbol (bs : list static_binding) :
  forallb plain_binding bs = true -> forallb no_symbol (map rbind bs) = true.
Proof.
  intros H. rewrite forallb_forall in H |- *. intros b Hb.
  apply in_map_iff in Hb as (b0 & <- & Hb). specialize (H b0 Hb).
  destruct b0; cbn; [ destruct (is_code_id_used sol id) | | ];
    try reflexivity; discriminate H.
Qed.

Lemma rbind_cc_in (bs : list static_binding) (id : code_id) (c1 : code) :
  Bind_code id c1 ∈ map rbind bs ->
  ∃ c, Bind_code id c ∈ bs
       ∧ c1 = rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id c.
Proof.
  intros H. apply in_map_iff in H as (b & Hb & Hin).
  destruct b as [id' c | id' | s const]; cbn [rbind_cc] in Hb;
    [ | discriminate Hb | discriminate Hb ].
  destruct (is_code_id_used sol id'); [ | discriminate Hb ].
  injection Hb as -> Hc. exists c. split; [ exact Hin | symmetry; exact Hc ].
Qed.

(* Code that keeps every result has as many results rebuilt. *)
Lemma rebuild_code_cc_results (id : code_id) (params : list variable)
    (mc : variable) (ret exn : continuation) (md : code_metadata)
    (body : expr) :
  kept_results_code sol ucids cc cdeps id params md ->
  length (code_result_kinds
            (rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id
               (Code params mc ret exn md body)))
  = length (code_result_kinds (Code params mc ret exn md body)).
Proof.
  intros [Hch | (ks & m & rds & Hch & Hk & _ & Hr)];
    cbn [rebuild_code_cc]; rewrite Hch; cbv zeta;
    unfold code_result_kinds, code_result_arity; [ reflexivity | ].
  cbn [changed_code_metadata_with changed_code_metadata cm_result_arity
       arity_of_decisions unarize flat_map unarize_component].
  rewrite unarize_singletons, app_nil_r, kept_kinds_all by exact Hk.
  exact Hr.
Qed.

End RbindCc.

(* ======================================================================== *)
(* The unit                                                                 *)
(* ======================================================================== *)

(* The static bindings of a unit of the class, which come first. *)
Definition unit_bindings (e : expr) : list static_binding :=
  match e with
  | Let_static bs _ => bs
  | _ => []
  end.

(* The facts of the unit and those of its first rebuild, related by a
   renaming, where the code of the unit keeps its calling convention or
   has its last parameters deleted and its results kept, and the calls of
   code that changes give the first arguments. *)
Theorem cc_unit_facts (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (pdc : bool) (AP : node -> Prop)
    (args_cond : apply_expr -> bool) :
  (∀ en ap,
     apply_calling_convention_change (traverse_unit flag u e)
       (solution_of_tables T) (fun n => mem_node n cannot_change)
       (unit_code_deps flag u e) (static_names code_ids_bound e)
       (bound_code_metadata e) ap
     = Not_changing_calling_convention ->
     args_cond ap = true ->
     Forall2 (arg_le AP)
       (rebuild_arguments (traverse_unit flag u e) (solution_of_tables T) en
          ap)
       (ap_args ap)) ->
  (∀ en ap pds rds,
     apply_calling_convention_change (traverse_unit flag u e)
       (solution_of_tables T) (fun n => mem_node n cannot_change)
       (unit_code_deps flag u e) (static_names code_ids_bound e)
       (bound_code_metadata e) ap
     = Changing_calling_convention pds rds ->
     args_cond ap = true ->
     forallb is_kept rds = true
     ∧ length (unarize (arity_of_decisions rds))
       = length (unarize (ap_return_arity ap))
     ∧ Forall2 (arg_le AP) (changed_args (solution_of_tables T) en ap pds)
         (firstn (length (changed_args (solution_of_tables T) en ap pds))
            (ap_args ap))) ->
  unit_calls_ok args_cond e = true ->
  plain_unit e = true ->
  (∀ id params mc ret exn md body,
     Bind_code id (Code params mc ret exn md body) ∈ unit_bindings e ->
     cm_is_tupled md = false
     ∧ kept_results_code (solution_of_tables T)
         (static_names code_ids_bound e) (fun n => mem_node n cannot_change)
         (unit_code_deps flag u e) id params md) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  ∃ (r : list (node * node)) (L1 L : list fact),
    traverse_unit flag u e = facts_of_list L
    ∧ traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)
      = facts_of_list L1
    ∧ keys_made r
    ∧ (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) AP (rename_fact r g) L).
Proof.
  intros Hargs Hch Hco Hpu Hkr Hpr Hcl.
  unfold first_rebuild, rebuild_unit_cc_from_tables, rebuild_unit_cc.
  set (F := traverse_unit flag u e) in *.
  set (sol := solution_of_tables T) in *.
  set (cc := fun n => mem_node n cannot_change) in *.
  set (cdeps := unit_code_deps flag u e) in *.
  set (ucids := static_names code_ids_bound e) in *.
  set (codes := bound_code_metadata e) in *.
  set (ff := fresh_name (names_of e)).
  set (pres := should_preserve_of_flag flag) in *.
  set (prepared := unit_code_ids_prepared e).
  set (e1 := rebuild_expr_cc F sol cc cdeps pdc ucids codes ff None empty_env
               e).
  set (syms := static_names symbols_of_binding e).
  set (A := unit_end syms (traverse (unit_env flag u e) e start_acc)).
  assert (HF : F = facts_of_list (acc_facts A))
    by exact (traverse_unit_eq flag u e).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local F T Hcl)
    as HS.
  pose proof (closed_accessor is_local T F (acc_facts A) HF HS) as Hacc.
  assert (Core : ∃ r X1 X,
             sim sol AP X1 X r
               (unit_end syms (traverse (unit_env flag u e1) e1 start_acc)) A
             ∧ static_names symbols_of_binding e1 = syms).
  { destruct (plain_unit_cases e Hpu)
      as [(bs & body & Ee & Hpb & Hd & Hb) | Hplain].
    - subst e. cbn [unit_calls_ok] in Hco.
      apply andb_true_iff in Hco as [Hcobs Hcob].
      rewrite forallb_forall in Hcobs.
      assert (Hcob' : ∀ id c, Bind_code id c ∈ bs ->
                calls_ok args_cond (code_body c) = true)
        by (intros id c Hc; exact (Hcobs _ Hc)).
      assert (Hstb : ∀ f, static_names f body = [])
        by (intros f; exact (proj1 (static_names_plain f) body Hb)).
      cbn [unit_bindings] in Hkr.
      assert (Hkr' : ∀ id params mc ret exn md body,
                Bind_code id (Code params mc ret exn md body) ∈ bs ->
                kept_results_code sol ucids cc cdeps id params md)
        by (intros id params mc ret exn md body0 H;
            exact (proj2 (Hkr id params mc ret exn md body0 H))).
      assert (Hle : Forall (le_binding sol cc cdeps ucids) bs).
      { apply Forall_forall. intros b Hb0. rewrite forallb_forall in Hpb.
        specialize (Hpb b Hb0).
        destruct b as [id c | id | s const]; cbn in Hpb |- *;
          [ | exact I | discriminate Hpb ].
        destruct c as [params mc ret exn md cbody].
        destruct (Hkr id params mc ret exn md cbody Hb0)
          as [Ht [Hc | (ks & m & rds & Hc & _)]].
        - split; [ exact Ht | left; exact Hc ].
        - split; [ exact Ht | right; exists ks, m, rds; exact Hc ]. }
      set (bs1 := map (rbind_cc F sol cc cdeps pdc ucids codes ff) bs).
      set (body1 := rebuild_expr_cc F sol cc cdeps pdc ucids codes ff None
                      (bind_variables empty_env []) body).
      assert (Ee1 : e1 = Let_static bs1 body1).
      { unfold e1, bs1.
        rewrite <- (rebuild_bindings_cc_le F sol cc cdeps pdc ucids codes ff
                      empty_env bs Hle).
        reflexivity. }
      destruct (proj1 (rebuilt_plain_cc F sol pdc ucids ff cc cdeps codes)
                  body Hb (bind_variables empty_env []) eq_refl) as [P1 P2].
      assert (Hstb1 : ∀ f, static_names f body1 = [])
        by (intros f; exact (proj1 (static_names_plain f) body1 P1)).
      unfold A. rewrite Ee1.
      set (env1 := unit_env flag u (Let_static bs1 body1)).
      set (env := unit_env flag u (Let_static bs body)).
      cbn [traverse].
      rewrite (static_fold_id env1 bs1
                 (rbind_cc_no_symbol F sol cc cdeps pdc ucids codes ff bs
                    Hpb)).
      rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)).
      set (P1' := List.fold_left (fun a b => prepare_binding b a) bs1
                    start_acc).
      set (P0 := List.fold_left (fun a b => prepare_binding b a) bs start_acc).
      assert (Hnd : NoDup (flat_map code_ids_bound bs))
        by (apply distinct_NoDup; exact Hd).
      destruct (step_prepare_bindings_le F sol cc cdeps pdc ucids codes ff AP
                  bs [] start_acc start_acc (sim_start sol AP) eq_refl
                  eq_refl)
        as (r1 & S1 & HaP & HcP & Hcds1).
      { intros id cd1 L. discriminate L. }
      { intros id _. reflexivity. }
      { exact Hle. }
      { exact Hnd. }
      { intros id _. reflexivity. }
      fold bs1 P1' P0 in S1, HaP, HcP, Hcds1.
      set (cds1 := acc_code_deps P1') in *.
      set (cds := acc_code_deps P0) in *.
      assert (Hprep : ∀ id, among id prepared = true <->
                             ∃ c, Bind_code id c ∈ bs).
      { intros id. unfold prepared, unit_code_ids_prepared.
        cbn [FlambdaReaperFlowSpec.unit_codes].
        rewrite (proj1 unit_codes_plain body Hb), app_nil_r.
        rewrite among_In, in_map_iff. split.
        - intros ([id' c] & Eid & Hin). cbn [fst] in Eid. subst id'.
          apply in_flat_map in Hin as (b & Hb' & Hin).
          destruct b as [i0 c0 | i0 | s0 k0]; cbn in Hin; try contradiction.
          destruct Hin as [Heq | []]. injection Heq as -> ->.
          exists c. exact Hb'.
        - intros (c & Hc). exists (id, c). split; [ reflexivity | ].
          apply in_flat_map. exists (Bind_code id c).
          split; [ exact Hc | left; reflexivity ]. }
      assert (Hcode : ∀ id, apply_code_ok sol prepared id = true ->
                            code_ok cds1 cds id).
      { intros id Hok L1. unfold cds1, P1' in L1.
        apply prepare_fold_lookup_none in L1 as [Hn1 _].
        unfold cds, P0. rewrite prepare_fold_lookup_other; [ reflexivity | ].
        intros c Hc.
        assert (Hu : s_has_usage sol (Node_code_id id) = true).
        { unfold apply_code_ok in Hok.
          destruct (among id prepared) eqn:Ea; [ exact Hok | ].
          exfalso. assert (Ht : among id prepared = true)
            by (apply Hprep; exists c; exact Hc).
          congruence. }
        apply (Hn1 (rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id
                      c)).
        unfold bs1. apply in_map_iff. exists (Bind_code id c).
        split; [ | exact Hc ]. cbn [rbind_cc]. unfold is_code_id_used.
        rewrite Hu. reflexivity. }
      unfold plain_rebuild in Hpr. cbv beta zeta iota in Hpr.
      apply andb_true_iff in Hpr as [Hprs Hprb0].
      assert (Hprb : ∀ id c, Bind_code id c ∈ bs ->
                plain_rebuild_expr F sol pdc pres ucids prepared []
                  (code_body c) = true).
      { intros id c Hc. rewrite forallb_forall in Hprs. exact (Hprs _ Hc). }
      assert (Hused : ∀ id c, Bind_code id c ∈ bs ->
                is_code_id_used sol id = true -> lookup id cds1 <> None).
      { intros id c Hc Hu. unfold cds1, P1'.
        apply (prepare_fold_lookup_some id
                 (rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id c)).
        unfold bs1. apply in_map_iff. exists (Bind_code id c).
        split; [ | exact Hc ]. cbn [rbind_cc]. rewrite Hu. reflexivity. }
      assert (Hret : cds_ret cds1 cds).
      { intros id cd1 cd L1 L0.
        destruct (prepare_fold_code_return id cd1 bs1 start_acc L1)
          as [(c1 & Hc1 & Hl1) | Hl1]; [ | discriminate Hl1 ].
        destruct (prepare_fold_code_return id cd bs start_acc L0)
          as [(c & Hc & Hl) | Hl]; [ | discriminate Hl ].
        rewrite Hl1, Hl.
        destruct (rbind_cc_in F sol cc cdeps pdc ucids codes ff bs id c1 Hc1)
          as (c0 & Hc0 & ->).
        rewrite (nodup_code_bound bs id c0 c Hnd Hc0 Hc).
        destruct c as [params mc ret exn md cbody].
        exact (rebuild_code_cc_results F sol cc cdeps pdc ucids codes ff id
                 params mc ret exn md cbody
                 (Hkr' id params mc ret exn md cbody Hc)). }
      assert (Henvs : envs_ok pres ucids env1 env).
      { split; [ reflexivity | split; [ reflexivity | split ] ].
        - cbn [env1 env unit_env env_value_slots_to_keep
               projected_value_slots].
          intros w Hw. apply in_app_or in Hw as [Hw | Hw]; apply in_or_app.
          + left. exact (rbind_cc_pvs F sol cc cdeps pdc ucids codes ff bs
                           Hpb w Hw).
          + right. exact (P2 w Hw).
        - cbn [env1 env unit_env env_unit_code_ids static_names].
          unfold bs1. rewrite rbind_cc_code_ids, Hstb, Hstb1. split;
            [ reflexivity | ].
          unfold ucids. cbn [static_names]. rewrite Hstb.
          rewrite code_ids_of_bindings. reflexivity. }
      set (B1 := List.fold_left (fun a b => traverse_binding env1 b a) bs1 P1').
      set (B0 := List.fold_left (fun a b => traverse_binding env b a) bs P0).
      destruct (step_traverse_bindings_cc F sol pdc pres ucids prepared ff cc
                  cdeps codes cds1 cds (acc_facts A) AP args_cond Hacc Hcode
                  Hargs Hch env1 env bs r1 P1' P0 (proj1 S1) Hcds1 Hret Hpb
                  Hprb Hkr' Hused Hcob' Henvs)
        as (r2 & S2).
      { unfold A. fold env. cbn [traverse].
        rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)). fold P0.
        eapply incl_tran; [ | apply grows_facts, grows_unit_end ].
        apply grows_facts. apply (proj1 grows_traverse). exact Hb. }
      fold B1 B0 in S2.
      destruct S1 as (_ & He1 & Hk1). destruct S2 as (Hs2 & He2 & Hk2).
      destruct (step_body_end_cc F sol pdc pres ucids prepared ff cc cdeps
                  codes cds1 cds (acc_facts A) AP args_cond Hacc Hcode Hargs
                  Hch env1 env body (bind_variables empty_env []) r2 B1 B0
                  syms (unit_exn u) (unit_return u) Hb eq_refl eq_refl Hprb0
                  Hcob Hs2)
        as (r3 & Hs3).
      + exact (cds_le_ext _ _ _ _ _ _ He2 Hk2 Hcds1).
      + exact (ext_trans _ _ _ _ _ Hk1 He1 He2).
      + assert (E3 : acc_next start_acc = 3%positive) by reflexivity.
        unfold B1, bs1 in *. lia.
      + reflexivity.
      + reflexivity.
      + reflexivity.
      + exact Henvs.
      + unfold A. fold env. cbn [traverse].
        rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)).
        reflexivity.
      + exists r3, cds1, cds. split; [ exact Hs3 | ].
        unfold syms. cbn [static_names]. unfold bs1.
        rewrite rbind_cc_symbols, Hstb, Hstb1. reflexivity.
    - assert (Hst : ∀ f, static_names f e = [])
        by (intros f; exact (proj1 (static_names_plain f) e Hplain)).
      destruct (proj1 (rebuilt_plain_cc F sol pdc ucids ff cc cdeps codes) e
                  Hplain empty_env eq_refl) as [P1 P2].
      assert (Hst1 : ∀ f, static_names f e1 = [])
        by (intros f; exact (proj1 (static_names_plain f) e1 P1)).
      destruct (step_body_end_cc F sol pdc pres ucids prepared ff cc cdeps
                  codes [] [] (acc_facts A) AP args_cond Hacc
                  (fun id _ H => H) Hargs Hch
                  (unit_env flag u e1) (unit_env flag u e) e empty_env []
                  start_acc start_acc syms (unit_exn u) (unit_return u)
                  Hplain eq_refl eq_refl) as (r & Hs).
      + rewrite (plain_rebuild_term F sol pdc pres e Hplain) in Hpr.
        exact Hpr.
      + rewrite (unit_calls_ok_term args_cond e Hplain) in Hco. exact Hco.
      + apply sim_start.
      + intros id cd1 L. discriminate L.
      + apply ext_refl.
      + cbn. lia.
      + reflexivity.
      + reflexivity.
      + reflexivity.
      + split; [ reflexivity | split; [ reflexivity | split; [ exact P2 | ] ] ].
        cbn [unit_env env_unit_code_ids]. unfold ucids.
        rewrite !Hst, Hst1. split; reflexivity.
      + reflexivity.
      + exists r, [], []. split; [ exact Hs | ]. unfold syms.
        rewrite Hst, Hst1. reflexivity. }
  destruct Core as (r & X1 & X & Hs & Esyms).
  exists r, (acc_facts (unit_end syms (traverse (unit_env flag u e1) e1
                                         start_acc))), (acc_facts A).
  split; [ exact HF | split ].
  - rewrite (traverse_unit_eq flag u e1), Esyms. reflexivity.
  - split; [ exact (sim_keys _ _ _ _ _ _ _ Hs)
           | exact (sim_facts _ _ _ _ _ _ _ Hs) ].
Qed.
