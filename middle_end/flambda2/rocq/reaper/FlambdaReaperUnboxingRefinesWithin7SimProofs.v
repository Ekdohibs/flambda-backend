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

(* The relation of the two runs of the traversal of
   FlambdaReaperUnboxingRefinesWithin5SimProofs.v with the condition on the
   arguments asked only of the calls that the first rebuild keeps
   ([kept_calls_ok] of FlambdaReaperUnboxingRefinesWithin7Spec.v). Nothing
   here needs review.

   The run of the first rebuilt unit traverses the code of the unit only
   where its code id has a use; the code that the rebuild deletes is
   traversed by the unit's run alone, which relates nothing of its calls.
   [step_traverse_bindings_kept] and [plain_unit_facts_kept] are
   [step_traverse_bindings] and [plain_unit_facts] there with the
   condition asked of the code whose code id has a use. *)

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
  FlambdaReaperUnboxingRefinesWithin5SimProofs
  FlambdaReaperUnboxingRefinesWithin7Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin4Proofs.
Import ListNotations.

Lemma kept_calls_ok_term (P : apply_expr -> bool) (sol : solution)
    (e : expr) :
  plain_expr e = true -> kept_calls_ok P sol e = calls_ok P e.
Proof. destruct e; try reflexivity. discriminate. Qed.

Section Bindings.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable pres : should_preserve_direct_calls.
Variable ucids : list code_id.
Variable prepared : list code_id.
Variable ff : positive.
Variables cds1 cds : finite_map code_dep.
Variable Lfin : list fact.
Variable AP : Prop.
Variable args_cond : apply_expr -> bool.

Hypothesis Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
  s_has_usage sol x = true -> s_has_usage sol s = true.
Hypothesis Hcode : ∀ id, apply_code_ok sol prepared id = true ->
  code_ok cds1 cds id.
Hypothesis Hargs : ∀ en ap, args_cond ap = true ->
  Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap).

Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).
Local Abbreviation envs_ok := (envs_ok pres ucids).

Lemma step_traverse_bindings_kept (env1 env : traverse_env)
    (bs : list static_binding) :
  ∀ (r : list (node * node)) (a1 a : acc),
    sim r a1 a -> cds_rel r (acc_next a1) cds1 cds ->
    forallb plain_binding bs = true ->
    (∀ id c, Bind_code id c ∈ bs ->
       plain_rebuild_expr F sol pdc pres ucids prepared [] (code_body c)
       = true) ->
    (∀ id c, Bind_code id c ∈ bs -> is_code_id_used sol id = true ->
       lookup id cds1 <> None) ->
    (∀ id c, Bind_code id c ∈ bs -> is_code_id_used sol id = true ->
       calls_ok args_cond (code_body c) = true) ->
    envs_ok env1 env ->
    incl (acc_facts (List.fold_left (fun a b => traverse_binding env b a)
                       bs a)) Lfin ->
    ∃ r', stepped r a1 r'
            (List.fold_left (fun a b => traverse_binding env1 b a)
               (map (rbind F sol pdc ucids ff) bs) a1)
            (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  induction bs as [ | b bs IH];
    intros r a1 a Hs Hcds Hpl Hpr Hused Hcob Henv Hinc.
  - exists r. apply stepped_refl. exact Hs.
  - cbn [forallb] in Hpl. apply andb_true_iff in Hpl as [Hb Hpl].
    cbn [map List.fold_left] in Hinc |- *.
    assert (Hrest : ∀ x, grows x (List.fold_left
                       (fun a b => traverse_binding env b a) bs x)).
    { intros x. apply grows_fold. intros a' b' Hb'.
      rewrite forallb_forall in Hpl. specialize (Hpl b' Hb').
      destruct b' as [id' c' | id' | s' const']; cbn in Hpl |- *;
        try apply grows_refl; try discriminate Hpl.
      exact (grows_traverse_code env id' c' a' Hpl). }
    assert (Hpr' : ∀ id c, Bind_code id c ∈ bs ->
              plain_rebuild_expr F sol pdc pres ucids prepared []
                (code_body c) = true)
      by (intros id c H; apply (Hpr id c); right; exact H).
    assert (Hused' : ∀ id c, Bind_code id c ∈ bs ->
              is_code_id_used sol id = true -> lookup id cds1 <> None)
      by (intros id c H; apply (Hused id c); right; exact H).
    assert (Hcob' : ∀ id c, Bind_code id c ∈ bs ->
              is_code_id_used sol id = true ->
              calls_ok args_cond (code_body c) = true)
      by (intros id c H; apply (Hcob id c); right; exact H).
    destruct b as [id c | id | s const]; cbn in Hb; try discriminate Hb.
    + cbn [rbind]. destruct (is_code_id_used sol id) eqn:Eu.
      * cbn [traverse_binding] in Hinc |- *.
        destruct (step_traverse_code F sol pdc pres ucids prepared ff cds1 cds
                    Lfin AP args_cond Hacc Hcode Hargs env1 env r a1 a id c Hb
                    (Hpr id c (or_introl eq_refl)) Hs Hcds
                    (Hused id c (or_introl eq_refl) Eu) Henv)
          as (r1 & (Hs1 & He1 & Hk1)).
        { eapply incl_tran; [ apply grows_facts, Hrest | exact Hinc ]. }
        { exact (Hcob id c (or_introl eq_refl) Eu). }
        destruct (IH r1 _ _ Hs1 (cds_rel_ext _ _ _ _ _ _ He1 Hk1 Hcds) Hpl
                    Hpr' Hused' Hcob' Henv Hinc) as (r2 & S2).
        exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
      * cbn [traverse_binding] in Hinc |- *.
        exact (IH r a1 _ (sim_grow _ _ _ _ _ _ _ _ Hs
                            (grows_traverse_code env id c a Hb))
                 Hcds Hpl Hpr' Hused' Hcob' Henv Hinc).
    + cbn [rbind traverse_binding] in Hinc |- *.
      exact (IH r a1 a Hs Hcds Hpl Hpr' Hused' Hcob' Henv Hinc).
Qed.

End Bindings.

(* [plain_unit_facts] with the condition on the arguments asked only of
   the calls that the first rebuild keeps. *)
Theorem plain_unit_facts_kept (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (pdc : bool) (AP : Prop)
    (args_cond : apply_expr -> bool) :
  (∀ en ap, args_cond ap = true ->
     Forall2 (arg_le AP)
       (rebuild_arguments (traverse_unit flag u e) (solution_of_tables T) en
          ap)
       (ap_args ap)) ->
  kept_calls_ok args_cond (solution_of_tables T) e = true ->
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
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
  intros Hargs Hco Hpu Hcc Hpr Hcl.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  rewrite E1. unfold rebuild_unit.
  set (F := traverse_unit flag u e) in *.
  set (sol := solution_of_tables T) in *.
  set (ucids := static_names code_ids_bound e) in *.
  set (ff := fresh_name (names_of e)).
  set (pres := should_preserve_of_flag flag) in *.
  set (prepared := unit_code_ids_prepared e).
  set (e1 := rebuild_expr F sol pdc ucids ff None empty_env e).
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
    - subst e. cbn [kept_calls_ok] in Hco.
      apply andb_true_iff in Hco as [Hcobs Hcob].
      rewrite forallb_forall in Hcobs.
      assert (Hcob' : ∀ id c, Bind_code id c ∈ bs ->
                is_code_id_used sol id = true ->
                calls_ok args_cond (code_body c) = true).
      { intros id c Hc Hu. specialize (Hcobs _ Hc). cbv beta iota in Hcobs.
        unfold is_code_id_used in Hu. rewrite Hu in Hcobs. exact Hcobs. }
      assert (Hstb : ∀ f, static_names f body = [])
        by (intros f; exact (proj1 (static_names_plain f) body Hb)).
      set (bs1 := map (rbind F sol pdc ucids ff) bs).
      set (body1 := rebuild_expr F sol pdc ucids ff None
                      (bind_variables empty_env []) body).
      assert (Ee1 : e1 = Let_static bs1 body1).
      { unfold e1, bs1.
        rewrite <- (rebuild_bindings_plain F sol pdc ucids ff empty_env bs Hpb).
        reflexivity. }
      destruct (proj1 (rebuilt_plain F sol pdc ucids ff) body Hb
                  (bind_variables empty_env []) eq_refl) as [P1 P2].
      assert (Hstb1 : ∀ f, static_names f body1 = [])
        by (intros f; exact (proj1 (static_names_plain f) body1 P1)).
      unfold A. rewrite Ee1.
      set (env1 := unit_env flag u (Let_static bs1 body1)).
      set (env := unit_env flag u (Let_static bs body)).
      cbn [traverse].
      rewrite (static_fold_id env1 bs1 (rbind_no_symbol F sol pdc ucids ff bs
                                          Hpb)).
      rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)).
      set (P1' := List.fold_left (fun a b => prepare_binding b a) bs1
                    start_acc).
      set (P0 := List.fold_left (fun a b => prepare_binding b a) bs start_acc).
      destruct (step_prepare_bindings F sol pdc ucids ff AP bs [] start_acc
                  start_acc (sim_start sol AP) eq_refl eq_refl)
        as (r1 & S1 & HaP & HcP & Hcds1).
      { intros id cd1 L. discriminate L. }
      { intros id _. reflexivity. }
      { exact Hpb. }
      { apply distinct_NoDup. exact Hd. }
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
        apply (Hn1 (rebuild_code F sol pdc ucids ff None id c)).
        unfold bs1. apply in_map_iff. exists (Bind_code id c).
        split; [ | exact Hc ]. cbn [rbind]. unfold is_code_id_used.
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
                 (rebuild_code F sol pdc ucids ff None id c)).
        unfold bs1. apply in_map_iff. exists (Bind_code id c).
        split; [ | exact Hc ]. cbn [rbind]. rewrite Hu. reflexivity. }
      assert (Henvs : envs_ok pres ucids env1 env).
      { split; [ reflexivity | split; [ reflexivity | split ] ].
        - cbn [env1 env unit_env env_value_slots_to_keep
               projected_value_slots].
          intros w Hw. apply in_app_or in Hw as [Hw | Hw]; apply in_or_app.
          + left. exact (rbind_pvs F sol pdc ucids ff bs Hpb w Hw).
          + right. exact (P2 w Hw).
        - cbn [env1 env unit_env env_unit_code_ids static_names].
          unfold bs1. rewrite rbind_code_ids, Hstb, Hstb1. split;
            [ reflexivity | ].
          unfold ucids. cbn [static_names]. rewrite Hstb.
          rewrite code_ids_of_bindings. reflexivity. }
      set (B1 := List.fold_left (fun a b => traverse_binding env1 b a) bs1 P1').
      set (B0 := List.fold_left (fun a b => traverse_binding env b a) bs P0).
      destruct (step_traverse_bindings_kept F sol pdc pres ucids prepared ff
                  cds1 cds (acc_facts A) AP args_cond Hacc Hcode Hargs env1 env
                  bs r1 P1' P0 (proj1 S1) Hcds1 Hpb Hprb Hused Hcob' Henvs)
        as (r2 & S2).
      { unfold A. fold env. cbn [traverse].
        rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)). fold P0.
        eapply incl_tran; [ | apply grows_facts, grows_unit_end ].
        apply grows_facts. apply (proj1 grows_traverse). exact Hb. }
      fold B1 B0 in S2.
      destruct S1 as (_ & He1 & Hk1). destruct S2 as (Hs2 & He2 & Hk2).
      destruct (step_body_end F sol pdc pres ucids prepared ff cds1 cds
                  (acc_facts A) AP args_cond Hacc Hcode Hargs env1 env body
                  (bind_variables empty_env []) r2 B1 B0 syms (unit_exn u)
                  (unit_return u) Hb eq_refl eq_refl Hprb0 Hcob Hs2)
        as (r3 & Hs3).
      + exact (cds_rel_ext _ _ _ _ _ _ He2 Hk2 Hcds1).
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
        rewrite rbind_symbols, Hstb, Hstb1. reflexivity.
    - assert (Hst : ∀ f, static_names f e = [])
        by (intros f; exact (proj1 (static_names_plain f) e Hplain)).
      destruct (proj1 (rebuilt_plain F sol pdc ucids ff) e Hplain empty_env
                  eq_refl) as [P1 P2].
      assert (Hst1 : ∀ f, static_names f e1 = [])
        by (intros f; exact (proj1 (static_names_plain f) e1 P1)).
      destruct (step_body_end F sol pdc pres ucids prepared ff [] []
                  (acc_facts A) AP args_cond Hacc (fun id _ H => H) Hargs
                  (unit_env flag u e1) (unit_env flag u e) e empty_env []
                  start_acc start_acc syms (unit_exn u) (unit_return u)
                  Hplain eq_refl eq_refl) as (r & Hs).
      + rewrite (plain_rebuild_term F sol pdc pres e Hplain) in Hpr.
        exact Hpr.
      + rewrite (kept_calls_ok_term args_cond sol e Hplain) in Hco.
        exact Hco.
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
