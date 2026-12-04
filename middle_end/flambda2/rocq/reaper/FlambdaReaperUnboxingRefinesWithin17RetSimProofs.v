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

(* The relation of the two runs of the traversal with a third form of the
   parameters of a continuation: made nodes that the renaming takes to
   the parameters of the unit that the mask keeps, as the return
   continuation of code whose last results the first rebuild deletes has
   them; and the call of code whose last results are deleted, returning
   to a continuation whose parameters in the first run are the first of
   those of the unit. Nothing here needs review: it is the part of the
   relation over the first rebuild for code whose last results are
   deleted that the steps read
   (FlambdaReaperUnboxingRefinesWithin17CcSimProofs.v covers code that
   keeps its results); the induction over it is in
   FlambdaReaperUnboxingRefinesWithin17RetIndProofs.v.

   [ps_rel2] is FlambdaReaperUnboxingRefinesWithin4SimProofs.ps_rel, or,
   where the continuation is masked, nodes of the first run that the
   renaming takes to those of the unit that the mask keeps ([env_relm],
   the relation of the environments with it, which [env_rel] implies:
   [env_rel_relm]). The steps of
   FlambdaReaperUnboxingRefinesWithin10PoisProofs.v and
   FlambdaReaperUnboxingRefinesWithin15SimProofs.v that read the
   parameters of a continuation are copied over it: [step_find_cont2],
   [step_apply_cont2] (an [Apply_cont] of such a continuation gives the
   kept parameters the arguments kept: [pairs_filter_kept_made]),
   [step_switch2], [step_apply2], [step_apply_le2] (a call whose
   continuation keeps every parameter, and whose exception continuation
   may be such a continuation). [step_apply_le3] is [step_apply_le2] for
   a call that returns fewer results in the first run, to a continuation
   whose mask keeps first parameters of the unit ([prefix_ok]): its
   parameters in the first run are, renamed, the first of those of the
   unit ([step_find_cont3], with
   FlambdaReaperUnboxingRefinesWithin15SimProofs.prefix_rel), as the call
   of known arity of FlambdaReaperUnboxingRefinesWithin15SimProofs.v
   asks of the nodes its results go to. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaBindersSpec
  FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperCallingConventions
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin15SimProofs
  FlambdaReaperUnboxingRefinesWithin17RetSpec.
Import ListNotations.

(* ======================================================================== *)
(* The relation                                                             *)
(* ======================================================================== *)

Definition ps_rel2 (r : list (node * node)) (k : positive)
    (m : option (list bool)) (ps1 ps : list node) : Prop :=
  ps_rel r k m ps1 ps
  ∨ ∃ mask, m = Some mask
            ∧ map (renamed r) ps1 = filter_kept mask ps
            ∧ all_below k ps1.

Definition conts_rel2 (r : list (node * node)) (k : positive)
    (m : option (list bool)) (o1 o : option (list node)) : Prop :=
  match o1, o with
  | Some ps1, Some ps => ps_rel2 r k m ps1 ps
  | None, None => m = None
  | _, _ => False
  end.

Record env_relm (K : list continuation) (masks : finite_map (list bool))
    (r : list (node * node)) (k : positive) (env1 env : traverse_env)
    : Prop := {
  erm_conts : ∀ c, c ∈ K ->
    conts_rel2 r k (lookup c masks) (lookup c (tconts env1))
      (lookup c (tconts env));
  erm_code : env_current_code_id env1 = env_current_code_id env;
  erm_pres : env_should_preserve_direct_calls env1
             = env_should_preserve_direct_calls env;
  erm_slots : incl (env_value_slots_to_keep env1)
                (env_value_slots_to_keep env);
  erm_ucids : env_unit_code_ids env1 = env_unit_code_ids env;
  erm_long : ∀ c mask ps, lookup c masks = Some mask ->
    lookup c (tconts env) = Some ps -> (length ps <= length mask)%nat
}.

Lemma conts_rel_rel2 (r : list (node * node)) (k : positive)
    (m : option (list bool)) (o1 o : option (list node)) :
  conts_rel r k m o1 o -> conts_rel2 r k m o1 o.
Proof.
  destruct o1, o; cbn; try contradiction; try exact (fun H => H).
  intros H. left. exact H.
Qed.

Lemma env_rel_relm (K : list continuation) (masks : finite_map (list bool))
    (r : list (node * node)) (k : positive) (env1 env : traverse_env) :
  (∀ c mask ps, lookup c masks = Some mask ->
     lookup c (tconts env) = Some ps -> (length ps <= length mask)%nat) ->
  env_rel K masks r k env1 env -> env_relm K masks r k env1 env.
Proof.
  intros Hl H. constructor; try apply H; [ | exact Hl ].
  intros c Hc. apply conts_rel_rel2. exact (er_conts _ _ _ _ _ _ H c Hc).
Qed.

Lemma ps_rel2_ext (r r' : list (node * node)) (k k' : positive)
    (m : option (list bool)) (ps1 ps : list node) :
  ext r r' k -> (k <= k')%positive -> ps_rel2 r k m ps1 ps ->
  ps_rel2 r' k' m ps1 ps.
Proof.
  intros He Hk [H | (mask & Em & Hm & Hb)];
    [ left; exact (ps_rel_ext r r' k k' m ps1 ps He Hk H) | right ].
  exists mask. split; [ exact Em | ].
  split; [ | exact (all_below_mono k k' _ Hk Hb) ].
  rewrite (map_renamed_ext r r' k ps1 He Hb). exact Hm.
Qed.

Lemma env_relm_ext (K : list continuation) (masks : finite_map (list bool))
    (r r' : list (node * node)) (k k' : positive) (env1 env : traverse_env) :
  ext r r' k -> (k <= k')%positive -> env_relm K masks r k env1 env ->
  env_relm K masks r' k' env1 env.
Proof.
  intros He Hk H. constructor; try apply H.
  intros c HcK. pose proof (erm_conts _ _ _ _ _ _ H c HcK) as Hc.
  destruct (lookup c (tconts env1)), (lookup c (tconts env)); auto.
  exact (ps_rel2_ext r r' k k' _ _ _ He Hk Hc).
Qed.

Lemma env_relm_incl (K K' : list continuation)
    (masks : finite_map (list bool)) (r : list (node * node)) (k : positive)
    (env1 env : traverse_env) :
  incl K' K -> env_relm K masks r k env1 env ->
  env_relm K' masks r k env1 env.
Proof.
  intros Hi H. constructor; try apply H.
  intros c Hc. exact (erm_conts _ _ _ _ _ _ H c (Hi c Hc)).
Qed.

(* ======================================================================== *)
(* The steps                                                                *)
(* ======================================================================== *)

(* The pairs of an [Apply_cont] of a continuation whose made parameters
   the renaming takes to those that the mask keeps. *)
Lemma pairs_filter_kept_made (sol : solution) (r : list (node * node))
    (mask : list bool) (ps1 ps : list node) (xs : list simple)
    (f : simple -> simple) :
  map (renamed r) ps1 = filter_kept mask ps ->
  (∀ s, simple_le sol (f s) s) ->
  ∀ q1 s1,
    (q1, s1) ∈ combine ps1 (filter_kept mask (map f xs)) ->
    ∃ s, (renamed r q1, s) ∈ combine ps xs ∧ simple_le sol s1 s.
Proof.
  intros Hm Hf q1 s1 H.
  apply (in_combine_map_l (renamed r)) in H. rewrite Hm in H.
  apply in_combine_filter_kept in H.
  apply in_combine_map_r in H as (s & -> & H). exists s.
  split; [ exact H | apply Hf ].
Qed.

Section Steps2.

Variable sol : solution.
Variable AP : node -> Prop.
Variables cds1 cds : finite_map code_dep.

Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

Lemma env_relm_stepped (K : list continuation)
    (masks : finite_map (list bool)) (env1 env : traverse_env)
    (r : list (node * node)) (a1 : acc) (r' : list (node * node))
    (a1' a' : acc) :
  env_relm K masks r (acc_next a1) env1 env -> stepped r a1 r' a1' a' ->
  env_relm K masks r' (acc_next a1') env1 env.
Proof.
  intros H (_ & He & Hk). exact (env_relm_ext _ _ _ _ _ _ _ _ He Hk H).
Qed.

Lemma step_find_cont2 (r : list (node * node)) (a1 a a1' a' : acc)
    (env1 env : traverse_env) (c : continuation) (m : option (list bool))
    (n1 n : nat) (ps1 ps : list node) :
  sim r a1 a ->
  conts_rel2 r (acc_next a1) m (lookup c (tconts env1))
    (lookup c (tconts env))
  -> (m = None -> n1 = n) ->
  find_cont env1 c n1 a1 = (ps1, a1') -> find_cont env c n a = (ps, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ ps_rel2 r' (acc_next a1') m ps1 ps.
Proof.
  intros Hs Hc Hn E1 E. unfold find_cont in E1, E.
  destruct (lookup c (tconts env1)) as [q1 | ] eqn:L1,
    (lookup c (tconts env)) as [q | ] eqn:L0; try contradiction.
  - injection E1 as <- <-. injection E as <- <-.
    exists r. split; [ apply stepped_refl; exact Hs | exact Hc ].
  - cbn in Hc. subst m.
    assert (Hc' : conts_rel r (acc_next a1) None (lookup c (tconts env1))
                    (lookup c (tconts env)))
      by (rewrite L1, L0; reflexivity).
    assert (E1' : find_cont env1 c n1 a1 = (ps1, a1'))
      by (unfold find_cont; rewrite L1; exact E1).
    assert (E' : find_cont env c n a = (ps, a'))
      by (unfold find_cont; rewrite L0; exact E).
    destruct (step_find_cont sol AP cds1 cds r a1 a a1' a' env1 env c None
                n1 n ps1 ps Hs Hc' Hn E1' E')
      as (r' & S & Hps).
    exists r'. split; [ exact S | left; exact Hps ].
Qed.

Lemma step_apply_cont2 (K : list continuation)
    (masks : finite_map (list bool)) (en : rebuild_env)
    (r : list (node * node)) (a1 a : acc) (env1 env : traverse_env)
    (ac ac1 : apply_cont) :
  sim r a1 a -> env_relm K masks r (acc_next a1) env1 env ->
  rconts en = masks ->
  ac_continuation ac ∈ K -> rewrite_apply_cont sol en ac = Some ac1 ->
  ∃ r', stepped r a1 r' (apply_cont_deps env1 ac1 a1)
          (apply_cont_deps env ac a).
Proof.
  intros Hs Henv Hen HkK E. unfold rewrite_apply_cont in E.
  destruct (existsb (simple_has_no_source sol) (ac_args ac));
    [ discriminate | ].
  injection E as <-. rewrite Hen. unfold apply_cont_deps.
  cbn [ac_args ac_continuation].
  set (k := ac_continuation ac). set (xs := ac_args ac).
  set (xs1 := match lookup k masks with
              | Some mask => filter_kept mask (map (rewrite_simple sol en) xs)
              | None => map (rewrite_simple sol en) xs
              end).
  destruct (find_cont env1 k (length xs1) a1) as [ps1 b1] eqn:K1.
  destruct (find_cont env k (length xs) a) as [ps b] eqn:K0.
  assert (Hcount : lookup k masks = None -> length xs1 = length xs).
  { intros Hn. unfold xs1. rewrite Hn. apply length_map. }
  destruct (step_find_cont2 r a1 a b1 b env1 env k (lookup k masks) _ _ ps1
              ps Hs (erm_conts _ _ _ _ _ _ Henv k HkK) Hcount K1 K0)
    as (r1 & (Hs1 & He1 & Hk1) & Hps).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys.
  exists r1. split; [ | split; [ exact He1 | rewrite acc_next_add_facts,
                                     acc_next_note_simples; exact Hk1 ] ].
  unfold xs1 in *. destruct (lookup k masks) as [mask | ].
  - destruct Hps as [(params & -> & ->) | (mask' & Em & Hm & Hb)].
    + apply step_aliases; [ exact Hs1 | | | ].
      * apply pairs_filter_kept; [ exact Hkeys
                                 | intros s; apply rewrite_simple_le ].
      * apply all_below_variables.
      * eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
        apply symbols_map_rewrite.
    + injection Em as <-. apply step_aliases; [ exact Hs1 | | exact Hb | ].
      * apply (pairs_filter_kept_made sol r1 mask ps1 ps xs _ Hm).
        intros s. apply rewrite_simple_le.
      * eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
        apply symbols_map_rewrite.
  - destruct Hps as [[Hm Hb] | (mask' & Em & _)]; [ | discriminate Em ].
    subst ps. apply step_aliases; [ exact Hs1 | | | ].
    + apply pairs_renamed. intros s. apply rewrite_simple_le.
    + exact Hb.
    + apply symbols_map_rewrite.
Qed.

Lemma step_switch2 (K : list continuation) (masks : finite_map (list bool))
    (en : rebuild_env) (r : list (node * node)) (a1 a : acc)
    (env1 env : traverse_env) (s : simple) (arms : list (Z * apply_cont)) :
  sim r a1 a -> env_relm K masks r (acc_next a1) env1 env ->
  rconts en = masks ->
  (∀ d ac1,
     (d, ac1)
     ∈ flat_map
         (fun '(d, ac) =>
            match rewrite_apply_cont sol en ac with
            | Some ac1 => [(d, ac1)]
            | None => []
            end) (Keyed.compact Z.eqb arms) ->
     ac_continuation ac1 ∈ K) ->
  ∃ r', stepped r a1 r'
          (traverse_switch env1 (rewrite_simple sol en s)
             (flat_map
                (fun '(d, ac) =>
                   match rewrite_apply_cont sol en ac with
                   | Some ac1 => [(d, ac1)]
                   | None => []
                   end) (Keyed.compact Z.eqb arms)) a1)
          (traverse_switch env s arms a).
Proof.
  intros Hs Henv Hen HK. unfold traverse_switch.
  pose proof (subrel_flat_map (rewrite_apply_cont sol en)
                (Keyed.compact Z.eqb arms)) as Hsub.
  set (arms1 := flat_map _ (Keyed.compact Z.eqb arms)) in *.
  assert (Hnd : NoDup (map fst arms1)).
  { apply (subrel_nodup_fst _ _ _ (fun p1 p H => proj1 H) Hsub).
    apply (keyed_distinct_NoDup Z.eqb z_eqb_decides_equality).
    exact (keyed_compact_distinct Z Z.eqb z_eqb_decides_equality _ arms). }
  rewrite (keyed_compact_nodup Z.eqb z_eqb_decides_equality arms1 Hnd).
  pose proof (step_cond_any_usage sol AP cds1 cds r a1 a env1 env
                (rewrite_simple sol en s) s
                Hs (erm_code _ _ _ _ _ _ Henv) (rewrite_simple_le sol en s)) as
                  Hs0.
  assert (Hn0 : acc_next (cond_any_usage env1 (rewrite_simple sol en s) a1)
                = acc_next a1).
  { unfold cond_any_usage. destruct (env_current_code_id env1);
      cbn; destruct (rewrite_simple sol en s); reflexivity. }
  destruct (step_fold_subrel sol AP cds1 cds
              (fun r0 b1 => env_relm K masks r0 (acc_next b1) env1 env)
              _ (fun a0 '(_, ac) => apply_cont_deps env1 ac a0)
              (fun a0 '(_, ac) => apply_cont_deps env ac a0) _ _ Hsub
              (env_relm_stepped K masks env1 env)) with (r := r)
    (a1 := cond_any_usage env1 (rewrite_simple sol en s) a1)
    (a := cond_any_usage env s a) as (r' & S).
  - intros [d1 ac1] [d ac] r0 b1 b Hin [_ Hac] Hi Hsb. cbn in Hac.
    apply (step_apply_cont2 K masks en r0 b1 b env1 env ac ac1 Hsb Hi Hen);
      [ | exact Hac ].
    rewrite <- (rewrite_apply_cont_continuation sol en ac ac1 Hac).
    exact (HK d1 ac1 Hin).
  - intros [d ac] a' _. apply grows_apply_cont_deps.
  - rewrite Hn0. exact Henv.
  - exact Hs0.
  - exists r'. destruct S as (Hs' & He & Hk). rewrite Hn0 in He, Hk.
    split; [ exact Hs' | split; [ exact He | exact Hk ] ].
Qed.


Lemma step_apply2 (K : list continuation) (masks : finite_map (list bool))
    (en : rebuild_env) (r : list (node * node)) (a1 a : acc)
    (env1 env : traverse_env) (ap ap1 : apply_expr) :
  sim r a1 a -> env_relm K masks r (acc_next a1) env1 env ->
  rconts en = masks ->
  ap_continuation ap ∈ K -> ap_exn_continuation ap ∈ K ->
  call_conts_kept masks ap = true ->
  ap_callee ap1 = ap_callee ap -> ap_args_arity ap1 = ap_args_arity ap ->
  ap_continuation ap1 = ap_continuation ap ->
  ap_exn_continuation ap1 = ap_exn_continuation ap ->
  ap_return_arity ap1 = ap_return_arity ap ->
  ap_exn_extra_args ap1 = rebuild_exn_extra_args sol en ap ->
  Forall2 (arg_le AP) (ap_args ap1) (ap_args ap) ->
  ck_rel cds1 cds (env_should_preserve_direct_calls env)
    (env_unit_code_ids env)
    (ap_call_kind ap1) (ap_call_kind ap) ->
  ∃ r', stepped r a1 r' (traverse_apply env1 ap1 a1) (traverse_apply env ap a).
Proof.
  intros Hs Henv Hen HkK HekK Hkept Hcal Har Hk Hek Hra Hex Hargs Hck.
  unfold call_conts_kept in Hkept. apply andb_true_iff in Hkept as [Hkr Hke].
  pose proof (exn_extra_simples_rebuilt sol en ap ap1 Hex) as Hxs.
  rewrite Hen in Hxs.
  unfold traverse_apply. rewrite Hk, Hek, Hra.
  set (k := ap_continuation ap) in *.
  set (ek := ap_exn_continuation ap) in *.
  set (n := length (unarize (ap_return_arity ap))).
  destruct (find_cont env1 k n a1) as [rs1 b1] eqn:K1.
  destruct (find_cont env k n a) as [rs b] eqn:K0.
  destruct (step_find_cont2 r a1 a b1 b env1 env k (lookup k masks) n n rs1 rs
              Hs (erm_conts _ _ _ _ _ _ Henv k HkK) (fun _ => eq_refl) K1 K0)
    as (r1 & (Hs1 & He1 & Hk1) & Hps1).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys1.
  assert (Hrs : map (renamed r1) rs1 = rs ∧ all_below (acc_next b1) rs1).
  { destruct (lookup k masks) as [mask | ] eqn:Lm;
      [ | destruct Hps1 as [Hps1 | (mask' & Em & _)];
          [ exact Hps1 | discriminate Em ] ].
    destruct Hps1 as [(params & -> & ->) | (mask' & Em & Hm & Hb)].
    - rewrite filter_kept_true by exact Hkr.
      split; [ apply map_renamed_variables; exact Hkeys1
             | apply all_below_variables ].
    - injection Em as <-. rewrite filter_kept_true in Hm by exact Hkr.
      split; [ exact Hm | exact Hb ]. }
  destruct Hrs as [Hrs Hbrs].
  assert (Hcount : lookup ek masks = None ->
                   S (length (ap_exn_extra_args ap1))
                   = S (length (ap_exn_extra_args ap))).
  { intros Hn. rewrite Hex. unfold rebuild_exn_extra_args. rewrite Hen.
    unfold ek in Hn. rewrite Hn.
    rewrite length_map. reflexivity. }
  destruct (find_cont env1 ek (S (length (ap_exn_extra_args ap1))) b1)
    as [eps1 c1] eqn:X1.
  destruct (find_cont env ek (S (length (ap_exn_extra_args ap))) b)
    as [eps c] eqn:X0.
  destruct (step_find_cont2 r1 b1 b c1 c env1 env ek (lookup ek masks) _ _
              eps1 eps Hs1
              (erm_conts _ _ _ _ _ _ (env_relm_ext _ _ _ _ _ _ _ _ He1 Hk1 Henv)
                 ek HekK)
              Hcount X1 X0)
    as (r2 & (Hs2 & He2 & Hk2) & Hps2).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys2.
  set (xs := exn_extra_simples ap) in *.
  (* The exception argument. *)
  assert (Exn : ∃ r3 e1 d1 e d,
    match eps1 with
    | [] => fresh c1
    | exn_param :: extra_params =>
      (exn_param,
       add_facts
         (map (fun '(p, s) => Fact_alias p (node_of_simple s))
            (combine extra_params (exn_extra_simples ap1)))
         (note_simples (exn_extra_simples ap1) c1))
    end = (e1, d1)
    ∧ match eps with
      | [] => fresh c
      | exn_param :: extra_params =>
        (exn_param,
         add_facts
           (map (fun '(p, s) => Fact_alias p (node_of_simple s))
              (combine extra_params xs))
           (note_simples xs c))
      end = (e, d)
    ∧ stepped r2 c1 r3 d1 d ∧ renamed r3 e1 = e ∧ below (acc_next d1) e1).
  { destruct (lookup ek masks) as [mask | ] eqn:Lm.
    - destruct Hps2 as [(params & -> & ->) | (mask' & Em & Hm & Hb2)].
      2:{
      injection Em as <-.
      destruct eps as [ | p rest].
      - destruct eps1 as [ | p1 rest1].
        + cbn [map]. destruct (fresh c1) as [e1 d1] eqn:F1,
            (fresh c) as [e d] eqn:F0.
          destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
            as (r3 & S3 & He & Hbe).
          exists r3, e1, d1, e, d. auto.
        + exfalso. replace (filter_kept mask (@nil node)) with (@nil node)
            in Hm by (destruct mask; reflexivity).
          discriminate Hm.
      - rewrite (filter_kept_head mask p rest Hke) in Hm.
        destruct eps1 as [ | p1 rest1]; [ discriminate Hm | ].
        cbn [map] in Hm. injection Hm as Hp1 Hrest.
        eexists r2, p1, _, p, _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ exact Hp1
                          | rewrite acc_next_add_facts,
                              acc_next_note_simples;
                            apply Hb2; left; reflexivity ] ].
        apply stepped_same; [ | rewrite acc_next_add_facts,
                                  acc_next_note_simples; lia ].
        rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
        + apply (pairs_filter_kept_made sol r2 (tl mask) rest1 rest xs _
                   Hrest).
          intros s. apply rewrite_simple_le.
        + intros q Hq. apply Hb2. right. exact Hq.
        + eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
          apply symbols_map_rewrite. }
      destruct params as [ | p rest].
      + cbn [map filter_kept]. replace (filter_kept mask (@nil variable))
          with (@nil variable) by (destruct mask; reflexivity).
        cbn [map]. destruct (fresh c1) as [e1 d1] eqn:F1,
          (fresh c) as [e d] eqn:F0.
        destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
          as (r3 & S3 & He & Hbe).
        exists r3, e1, d1, e, d. auto.
      + rewrite (filter_kept_head mask p rest Hke). cbn [map].
        eexists r2, (Node_variable p), _, (Node_variable p), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ apply renamed_variable'; exact Hkeys2
                          | rewrite acc_next_add_facts,
                              acc_next_note_simples; cbn; exact I ] ].
        apply stepped_same; [ | rewrite acc_next_add_facts,
                                  acc_next_note_simples; lia ].
        rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
        * apply pairs_filter_kept; [ exact Hkeys2 | ].
          intros s. apply rewrite_simple_le.
        * apply all_below_variables.
        * eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
          apply symbols_map_rewrite.
    - destruct Hps2 as [[Hm Hb2] | (mask' & Em & _)]; [ | discriminate Em ].
      destruct eps1 as [ | p1 rest1]; subst eps; cbn [map].
      + destruct (fresh c1) as [e1 d1] eqn:F1, (fresh c) as [e d] eqn:F0.
        destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
          as (r3 & S3 & He & Hbe).
        exists r3, e1, d1, e, d. auto.
      + eexists r2, p1, _, (renamed r2 p1), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ reflexivity | ] ].
        * apply stepped_same; [ | rewrite acc_next_add_facts,
                                    acc_next_note_simples; lia ].
          rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
          -- apply pairs_renamed. intros s. apply rewrite_simple_le.
          -- intros q Hq. apply Hb2. right. exact Hq.
          -- apply symbols_map_rewrite.
        * rewrite acc_next_add_facts, acc_next_note_simples.
          apply Hb2. left. reflexivity. }
  destruct Exn as (r3 & e1 & d1 & e & d & -> & -> & (Hs3 & He3 & Hk3) & Hre
                   & Hbe).
  assert (Ek : (acc_next a1 <= acc_next c1)%positive) by lia.
  destruct (step_call_kind sol AP cds1 cds r3 d1 d env1 env ap1 ap rs1 rs e1
              e Hs3
              (erm_code _ _ _ _ _ _ Henv) (erm_pres _ _ _ _ _ _ Henv)
              (erm_ucids _ _ _ _ _ _ Henv) Hcal Har Hargs) as (r4 & S4).
  - rewrite (map_renamed_ext r1 r3 (acc_next b1) rs1); [ exact Hrs | | exact
    Hbrs ].
    exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
  - exact (all_below_mono _ _ _ (Pos.le_trans _ _ _ Hk2 Hk3) Hbrs).
  - exact Hre.
  - exact Hbe.
  - exact Hck.
  - exists r4. eapply stepped_trans; [ | exact S4 ].
    split; [ exact Hs3 | split; [ | lia ] ].
    apply (ext_trans r r1 r3 _ (acc_next b1) Hk1 He1).
    exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
Qed.


Lemma step_apply_le2 (K : list continuation) (masks : finite_map (list bool))
    (en : rebuild_env) (r : list (node * node)) (a1 a : acc)
    (env1 env : traverse_env) (ap ap1 : apply_expr) :
  sim r a1 a -> env_relm K masks r (acc_next a1) env1 env ->
  rconts en = masks ->
  ap_continuation ap ∈ K -> ap_exn_continuation ap ∈ K ->
  call_conts_kept masks ap = true ->
  ap_callee ap1 = ap_callee ap ->
  ap_call_kind ap1 <> Indirect_unknown_arity ->
  ap_continuation ap1 = ap_continuation ap ->
  ap_exn_continuation ap1 = ap_exn_continuation ap ->
  ap_return_arity ap1 = ap_return_arity ap ->
  ap_exn_extra_args ap1 = rebuild_exn_extra_args sol en ap ->
  Forall2 (arg_le AP) (ap_args ap1)
    (firstn (length (ap_args ap1)) (ap_args ap)) ->
  ck_rel cds1 cds (env_should_preserve_direct_calls env)
    (env_unit_code_ids env)
    (ap_call_kind ap1) (ap_call_kind ap) ->
  ∃ r', stepped r a1 r' (traverse_apply env1 ap1 a1) (traverse_apply env ap a).
Proof.
  intros Hs Henv Hen HkK HekK Hkept Hcal Hnu Hk Hek Hra Hex Hargs Hck.
  unfold call_conts_kept in Hkept. apply andb_true_iff in Hkept as [Hkr Hke].
  pose proof (exn_extra_simples_rebuilt sol en ap ap1 Hex) as Hxs.
  rewrite Hen in Hxs.
  unfold traverse_apply. rewrite Hk, Hek, Hra.
  set (k := ap_continuation ap) in *.
  set (ek := ap_exn_continuation ap) in *.
  set (n := length (unarize (ap_return_arity ap))).
  destruct (find_cont env1 k n a1) as [rs1 b1] eqn:K1.
  destruct (find_cont env k n a) as [rs b] eqn:K0.
  destruct (step_find_cont2 r a1 a b1 b env1 env k
              (lookup k masks) n n rs1 rs
              Hs (erm_conts _ _ _ _ _ _ Henv k HkK) (fun _ => eq_refl) K1 K0)
    as (r1 & (Hs1 & He1 & Hk1) & Hps1).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys1.
  assert (Hrs : map (renamed r1) rs1 = rs ∧ all_below (acc_next b1) rs1).
  { destruct (lookup k masks) as [mask | ] eqn:Lm;
      [ | destruct Hps1 as [Hps1 | (mask' & Em & _)];
          [ exact Hps1 | discriminate Em ] ].
    destruct Hps1 as [(params & -> & ->) | (mask' & Em & Hm & Hb)].
    - rewrite filter_kept_true by exact Hkr.
      split; [ apply map_renamed_variables; exact Hkeys1
             | apply all_below_variables ].
    - injection Em as <-. rewrite filter_kept_true in Hm by exact Hkr.
      split; [ exact Hm | exact Hb ]. }
  destruct Hrs as [Hrs Hbrs].
  assert (Hcount : lookup ek masks = None ->
                   S (length (ap_exn_extra_args ap1))
                   = S (length (ap_exn_extra_args ap))).
  { intros Hn. rewrite Hex. unfold rebuild_exn_extra_args. rewrite Hen.
    unfold ek in Hn. rewrite Hn.
    rewrite length_map. reflexivity. }
  destruct (find_cont env1 ek (S (length (ap_exn_extra_args ap1))) b1)
    as [eps1 c1] eqn:X1.
  destruct (find_cont env ek (S (length (ap_exn_extra_args ap))) b)
    as [eps c] eqn:X0.
  destruct (step_find_cont2 r1 b1 b c1 c env1 env ek
              (lookup ek masks) _ _
              eps1 eps Hs1
              (erm_conts _ _ _ _ _ _ (env_relm_ext _ _ _ _ _ _ _ _ He1 Hk1 Henv)
                 ek HekK)
              Hcount X1 X0)
    as (r2 & (Hs2 & He2 & Hk2) & Hps2).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys2.
  set (xs := exn_extra_simples ap) in *.
  (* The exception argument. *)
  assert (Exn : ∃ r3 e1 d1 e d,
    match eps1 with
    | [] => fresh c1
    | exn_param :: extra_params =>
      (exn_param,
       add_facts
         (map (fun '(p, s) => Fact_alias p (node_of_simple s))
            (combine extra_params (exn_extra_simples ap1)))
         (note_simples (exn_extra_simples ap1) c1))
    end = (e1, d1)
    ∧ match eps with
      | [] => fresh c
      | exn_param :: extra_params =>
        (exn_param,
         add_facts
           (map (fun '(p, s) => Fact_alias p (node_of_simple s))
              (combine extra_params xs))
           (note_simples xs c))
      end = (e, d)
    ∧ stepped r2 c1 r3 d1 d ∧ renamed r3 e1 = e ∧ below (acc_next d1) e1).
  { destruct (lookup ek masks) as [mask | ] eqn:Lm.
    - destruct Hps2 as [(params & -> & ->) | (mask' & Em & Hm & Hb2)].
      2:{
      injection Em as <-.
      destruct eps as [ | p rest].
      - destruct eps1 as [ | p1 rest1].
        + cbn [map]. destruct (fresh c1) as [e1 d1] eqn:F1,
            (fresh c) as [e d] eqn:F0.
          destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
            as (r3 & S3 & He & Hbe).
          exists r3, e1, d1, e, d. auto.
        + exfalso. replace (filter_kept mask (@nil node)) with (@nil node)
            in Hm by (destruct mask; reflexivity).
          discriminate Hm.
      - rewrite (filter_kept_head mask p rest Hke) in Hm.
        destruct eps1 as [ | p1 rest1]; [ discriminate Hm | ].
        cbn [map] in Hm. injection Hm as Hp1 Hrest.
        eexists r2, p1, _, p, _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ exact Hp1
                          | rewrite acc_next_add_facts,
                              acc_next_note_simples;
                            apply Hb2; left; reflexivity ] ].
        apply stepped_same; [ | rewrite acc_next_add_facts,
                                  acc_next_note_simples; lia ].
        rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
        + apply (pairs_filter_kept_made sol r2 (tl mask) rest1 rest xs _
                   Hrest).
          intros s. apply rewrite_simple_le.
        + intros q Hq. apply Hb2. right. exact Hq.
        + eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
          apply symbols_map_rewrite. }
      destruct params as [ | p rest].
      + cbn [map filter_kept]. replace (filter_kept mask (@nil variable))
          with (@nil variable) by (destruct mask; reflexivity).
        cbn [map]. destruct (fresh c1) as [e1 d1] eqn:F1,
          (fresh c) as [e d] eqn:F0.
        destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
          as (r3 & S3 & He & Hbe).
        exists r3, e1, d1, e, d. auto.
      + rewrite (filter_kept_head mask p rest Hke). cbn [map].
        eexists r2, (Node_variable p), _, (Node_variable p), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ apply renamed_variable'; exact Hkeys2
                          | rewrite acc_next_add_facts,
                              acc_next_note_simples; cbn; exact I ] ].
        apply stepped_same; [ | rewrite acc_next_add_facts,
                                  acc_next_note_simples; lia ].
        rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
        * apply pairs_filter_kept; [ exact Hkeys2 | ].
          intros s. apply rewrite_simple_le.
        * apply all_below_variables.
        * eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
          apply symbols_map_rewrite.
    - destruct Hps2 as [[Hm Hb2] | (mask' & Em & _)]; [ | discriminate Em ].
      destruct eps1 as [ | p1 rest1]; subst eps; cbn [map].
      + destruct (fresh c1) as [e1 d1] eqn:F1, (fresh c) as [e d] eqn:F0.
        destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
          as (r3 & S3 & He & Hbe).
        exists r3, e1, d1, e, d. auto.
      + eexists r2, p1, _, (renamed r2 p1), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ reflexivity | ] ].
        * apply stepped_same; [ | rewrite acc_next_add_facts,
                                    acc_next_note_simples; lia ].
          rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
          -- apply pairs_renamed. intros s. apply rewrite_simple_le.
          -- intros q Hq. apply Hb2. right. exact Hq.
          -- apply symbols_map_rewrite.
        * rewrite acc_next_add_facts, acc_next_note_simples.
          apply Hb2. left. reflexivity. }
  destruct Exn as (r3 & e1 & d1 & e & d & -> & -> & (Hs3 & He3 & Hk3) & Hre
                   & Hbe).
  assert (Ek : (acc_next a1 <= acc_next c1)%positive) by lia.
  destruct (step_call_kind_le sol AP cds1 cds r3 d1 d env1 env ap1 ap rs1 rs
              e1 e Hs3
              (erm_code _ _ _ _ _ _ Henv) (erm_pres _ _ _ _ _ _ Henv)
              (erm_ucids _ _ _ _ _ _ Henv) Hcal Hnu Hargs) as (r4 & S4).
  - rewrite (map_renamed_ext r1 r3 (acc_next b1) rs1); [ | | exact Hbrs ].
    + rewrite <- Hrs. rewrite firstn_all2; [ reflexivity | ].
      rewrite length_map. lia.
    + exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
  - exact (all_below_mono _ _ _ (Pos.le_trans _ _ _ Hk2 Hk3) Hbrs).
  - exact Hre.
  - exact Hbe.
  - exact Hck.
  - exists r4. eapply stepped_trans; [ | exact S4 ].
    split; [ exact Hs3 | split; [ | lia ] ].
    apply (ext_trans r r1 r3 _ (acc_next b1) Hk1 He1).
    exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
Qed.



(* The continuation of a call that returns fewer results in the first run:
   its parameters in the first run are, renamed, the first of those of
   the unit. *)
Definition prefix_ok (m : option (list bool)) (o : option (list node))
    : Prop :=
  match m, o with
  | Some mask, Some ps =>
    ∃ j, ∀ (A : Type) (l : list A),
      length l = length ps -> filter_kept mask l = firstn j l
  | _, _ => True
  end.

Lemma kept_then_dropped_shape (mask : list bool) :
  kept_then_dropped mask = true ->
  ∃ n m, mask = repeat true n ++ repeat false m.
Proof.
  induction mask as [ | b mask IH]; intros H; [ exists 0%nat, 0%nat;
                                                 reflexivity | ].
  destruct b; cbn [kept_then_dropped] in H.
  - destruct (IH H) as (n & m & ->). exists (S n), m. reflexivity.
  - exists 0%nat, (S (length mask)). cbn [repeat app]. f_equal.
    clear IH. induction mask as [ | b mask IH]; [ reflexivity | ].
    cbn in H. apply andb_true_iff in H as [Hb H].
    destruct b; [ discriminate Hb | ]. cbn. f_equal. exact (IH H).
Qed.

Lemma prefix_ok_of (masks : finite_map (list bool)) (env : traverse_env)
    (c : continuation) :
  (∀ mask ps, lookup c masks = Some mask ->
     lookup c (tconts env) = Some ps -> (length ps <= length mask)%nat) ->
  match lookup c masks with
  | Some mask => kept_then_dropped mask
  | None => true
  end = true ->
  prefix_ok (lookup c masks) (lookup c (tconts env)).
Proof.
  intros Hl Hk. unfold prefix_ok.
  destruct (lookup c masks) as [mask | ] eqn:Lm; [ | exact I ].
  destruct (lookup c (tconts env)) as [ps | ] eqn:Lp; [ | exact I ].
  destruct (kept_then_dropped_shape mask Hk) as (n & m & ->).
  pose proof (Hl _ ps eq_refl eq_refl) as Hlen.
  rewrite length_app, !repeat_length in Hlen.
  exists n. intros A l Hll. apply filter_kept_prefix. lia.
Qed.

Lemma firstn_length_firstn' {A : Type} (j : nat) :
  ∀ l : list A, firstn (length (firstn j l)) l = firstn j l.
Proof.
  induction j as [ | j IH]; intros l; [ reflexivity | ].
  destruct l as [ | x l]; [ reflexivity | ].
  cbn [firstn length]. f_equal. apply IH.
Qed.

Lemma step_find_cont3 (r : list (node * node)) (a1 a a1' a' : acc)
    (env1 env : traverse_env) (c : continuation) (m : option (list bool))
    (n1 n : nat) (ps1 ps : list node) :
  sim r a1 a ->
  conts_rel2 r (acc_next a1) m (lookup c (tconts env1))
    (lookup c (tconts env))
  -> (n1 <= n)%nat -> prefix_ok m (lookup c (tconts env)) ->
  find_cont env1 c n1 a1 = (ps1, a1') -> find_cont env c n a = (ps, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ prefix_rel r' (acc_next a1') ps1 ps.
Proof.
  intros Hs Hc Hn Hp E1 E. unfold find_cont in E1, E.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hkeys.
  destruct (lookup c (tconts env1)) as [q1 | ] eqn:L1,
    (lookup c (tconts env)) as [q | ] eqn:L0; try contradiction.
  - injection E1 as <- <-. injection E as <- <-.
    exists r. split; [ apply stepped_refl; exact Hs | ].
    destruct Hc as [Hc | (mask & -> & Hm & Hb)].
    + destruct m as [mask | ].
      * destruct Hc as (params & -> & ->).
        destruct Hp as (j & Hj).
        assert (Hl : length params = length (map Node_variable params))
          by (rewrite List.length_map; reflexivity).
        rewrite (Hj _ params Hl).
        split; [ | apply all_below_variables ].
        rewrite map_renamed_variables by exact Hkeys.
        rewrite List.length_map, firstn_map, firstn_length_firstn'. reflexivity.
      * destruct Hc as [Hm Hb]. split; [ | exact Hb ].
        rewrite <- Hm. rewrite firstn_all2 by (rewrite List.length_map; lia).
        reflexivity.
    + destruct Hp as (j & Hj). rewrite (Hj _ q eq_refl) in Hm.
      split; [ | exact Hb ]. rewrite Hm.
      assert (Hl : length q1 = length (firstn j q))
        by (rewrite <- Hm, List.length_map; reflexivity).
      rewrite Hl, firstn_length_firstn'. reflexivity.
  - cbn in Hc. subst m.
    destruct (fresh_list n1 a1) as [xs1 b1] eqn:G1,
      (fresh_list n a) as [xs b] eqn:G0.
    injection E1 as <- <-. injection E as <- <-.
    destruct (step_fresh_list_le sol AP cds1 cds n1 n r a1 a b1 b xs1 xs Hn
                Hs G1 G0)
      as (r' & (Hs' & He & Hk) & [Hm Hb]).
    exists r'. split; [ split; [ | split; [ exact He | exact Hk ] ] | ].
    + apply sim_add; [ exact Hs' | ]. intros g Hg.
      apply in_map_iff in Hg as (p1 & <- & Hp1). split.
      * apply fact_ok_here. apply in_map_iff. exists (renamed r' p1).
        split; [ reflexivity | ].
        apply (in_firstn_in (length xs1)). rewrite <- Hm. apply in_map.
        exact Hp1.
      * intros x [<- | []]. exact (Hb p1 Hp1).
    + split; [ exact Hm | exact Hb ].
Qed.


Lemma step_apply_le3 (K : list continuation) (masks : finite_map (list bool))
    (en : rebuild_env) (r : list (node * node)) (a1 a : acc)
    (env1 env : traverse_env) (ap ap1 : apply_expr) :
  sim r a1 a -> env_relm K masks r (acc_next a1) env1 env ->
  rconts en = masks ->
  ap_continuation ap ∈ K -> ap_exn_continuation ap ∈ K ->
  match lookup (ap_exn_continuation ap) masks with
  | Some (keep :: _) => keep
  | Some [] | None => true
  end = true ->
  prefix_ok (lookup (ap_continuation ap) masks)
    (lookup (ap_continuation ap) (tconts env)) ->
  ap_callee ap1 = ap_callee ap ->
  ap_call_kind ap1 <> Indirect_unknown_arity ->
  ap_continuation ap1 = ap_continuation ap ->
  ap_exn_continuation ap1 = ap_exn_continuation ap ->
  (length (unarize (ap_return_arity ap1))
   <= length (unarize (ap_return_arity ap)))%nat ->
  ap_exn_extra_args ap1 = rebuild_exn_extra_args sol en ap ->
  Forall2 (arg_le AP) (ap_args ap1)
    (firstn (length (ap_args ap1)) (ap_args ap)) ->
  ck_rel cds1 cds (env_should_preserve_direct_calls env)
    (env_unit_code_ids env)
    (ap_call_kind ap1) (ap_call_kind ap) ->
  ∃ r', stepped r a1 r' (traverse_apply env1 ap1 a1) (traverse_apply env ap a).
Proof.
  intros Hs Henv Hen HkK HekK Hke Hpre Hcal Hnu Hk Hek Hra Hex Hargs Hck.
  pose proof (exn_extra_simples_rebuilt sol en ap ap1 Hex) as Hxs.
  rewrite Hen in Hxs.
  unfold traverse_apply. rewrite Hk, Hek.
  set (k := ap_continuation ap) in *.
  set (ek := ap_exn_continuation ap) in *.
  set (n1 := length (unarize (ap_return_arity ap1))) in *.
  set (n := length (unarize (ap_return_arity ap))) in *.
  destruct (find_cont env1 k n1 a1) as [rs1 b1] eqn:K1.
  destruct (find_cont env k n a) as [rs b] eqn:K0.
  destruct (step_find_cont3 r a1 a b1 b env1 env k (lookup k masks) n1 n rs1
              rs Hs (erm_conts _ _ _ _ _ _ Henv k HkK) Hra Hpre K1 K0)
    as (r1 & (Hs1 & He1 & Hk1) & [Hrs Hbrs]).
  assert (Hcount : lookup ek masks = None ->
                   S (length (ap_exn_extra_args ap1))
                   = S (length (ap_exn_extra_args ap))).
  { intros Hn. rewrite Hex. unfold rebuild_exn_extra_args. rewrite Hen.
    unfold ek in Hn. rewrite Hn.
    rewrite length_map. reflexivity. }
  destruct (find_cont env1 ek (S (length (ap_exn_extra_args ap1))) b1)
    as [eps1 c1] eqn:X1.
  destruct (find_cont env ek (S (length (ap_exn_extra_args ap))) b)
    as [eps c] eqn:X0.
  destruct (step_find_cont2 r1 b1 b c1 c env1 env ek
              (lookup ek masks) _ _
              eps1 eps Hs1
              (erm_conts _ _ _ _ _ _ (env_relm_ext _ _ _ _ _ _ _ _ He1 Hk1 Henv)
                 ek HekK)
              Hcount X1 X0)
    as (r2 & (Hs2 & He2 & Hk2) & Hps2).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys2.
  set (xs := exn_extra_simples ap) in *.
  (* The exception argument. *)
  assert (Exn : ∃ r3 e1 d1 e d,
    match eps1 with
    | [] => fresh c1
    | exn_param :: extra_params =>
      (exn_param,
       add_facts
         (map (fun '(p, s) => Fact_alias p (node_of_simple s))
            (combine extra_params (exn_extra_simples ap1)))
         (note_simples (exn_extra_simples ap1) c1))
    end = (e1, d1)
    ∧ match eps with
      | [] => fresh c
      | exn_param :: extra_params =>
        (exn_param,
         add_facts
           (map (fun '(p, s) => Fact_alias p (node_of_simple s))
              (combine extra_params xs))
           (note_simples xs c))
      end = (e, d)
    ∧ stepped r2 c1 r3 d1 d ∧ renamed r3 e1 = e ∧ below (acc_next d1) e1).
  { destruct (lookup ek masks) as [mask | ] eqn:Lm.
    - destruct Hps2 as [(params & -> & ->) | (mask' & Em & Hm & Hb2)].
      2:{
      injection Em as <-.
      destruct eps as [ | p rest].
      - destruct eps1 as [ | p1 rest1].
        + cbn [map]. destruct (fresh c1) as [e1 d1] eqn:F1,
            (fresh c) as [e d] eqn:F0.
          destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
            as (r3 & S3 & He & Hbe).
          exists r3, e1, d1, e, d. auto.
        + exfalso. replace (filter_kept mask (@nil node)) with (@nil node)
            in Hm by (destruct mask; reflexivity).
          discriminate Hm.
      - rewrite (filter_kept_head mask p rest Hke) in Hm.
        destruct eps1 as [ | p1 rest1]; [ discriminate Hm | ].
        cbn [map] in Hm. injection Hm as Hp1 Hrest.
        eexists r2, p1, _, p, _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ exact Hp1
                          | rewrite acc_next_add_facts,
                              acc_next_note_simples;
                            apply Hb2; left; reflexivity ] ].
        apply stepped_same; [ | rewrite acc_next_add_facts,
                                  acc_next_note_simples; lia ].
        rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
        + apply (pairs_filter_kept_made sol r2 (tl mask) rest1 rest xs _
                   Hrest).
          intros s. apply rewrite_simple_le.
        + intros q Hq. apply Hb2. right. exact Hq.
        + eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
          apply symbols_map_rewrite. }
      destruct params as [ | p rest].
      + cbn [map filter_kept]. replace (filter_kept mask (@nil variable))
          with (@nil variable) by (destruct mask; reflexivity).
        cbn [map]. destruct (fresh c1) as [e1 d1] eqn:F1,
          (fresh c) as [e d] eqn:F0.
        destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
          as (r3 & S3 & He & Hbe).
        exists r3, e1, d1, e, d. auto.
      + rewrite (filter_kept_head mask p rest Hke). cbn [map].
        eexists r2, (Node_variable p), _, (Node_variable p), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ apply renamed_variable'; exact Hkeys2
                          | rewrite acc_next_add_facts,
                              acc_next_note_simples; cbn; exact I ] ].
        apply stepped_same; [ | rewrite acc_next_add_facts,
                                  acc_next_note_simples; lia ].
        rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
        * apply pairs_filter_kept; [ exact Hkeys2 | ].
          intros s. apply rewrite_simple_le.
        * apply all_below_variables.
        * eapply incl_tran; [ apply symbols_sublist, filter_kept_incl | ].
          apply symbols_map_rewrite.
    - destruct Hps2 as [[Hm Hb2] | (mask' & Em & _)]; [ | discriminate Em ].
      destruct eps1 as [ | p1 rest1]; subst eps; cbn [map].
      + destruct (fresh c1) as [e1 d1] eqn:F1, (fresh c) as [e d] eqn:F0.
        destruct (step_fresh sol AP cds1 cds r2 c1 c d1 d e1 e Hs2 F1 F0)
          as (r3 & S3 & He & Hbe).
        exists r3, e1, d1, e, d. auto.
      + eexists r2, p1, _, (renamed r2 p1), _.
        split; [ reflexivity | split; [ reflexivity | ] ].
        split; [ | split; [ reflexivity | ] ].
        * apply stepped_same; [ | rewrite acc_next_add_facts,
                                    acc_next_note_simples; lia ].
          rewrite Hxs. apply step_aliases; [ exact Hs2 | | | ].
          -- apply pairs_renamed. intros s. apply rewrite_simple_le.
          -- intros q Hq. apply Hb2. right. exact Hq.
          -- apply symbols_map_rewrite.
        * rewrite acc_next_add_facts, acc_next_note_simples.
          apply Hb2. left. reflexivity. }
  destruct Exn as (r3 & e1 & d1 & e & d & -> & -> & (Hs3 & He3 & Hk3) & Hre
                   & Hbe).
  assert (Ek : (acc_next a1 <= acc_next c1)%positive) by lia.
  destruct (step_call_kind_le sol AP cds1 cds r3 d1 d env1 env ap1 ap rs1 rs
              e1 e Hs3
              (erm_code _ _ _ _ _ _ Henv) (erm_pres _ _ _ _ _ _ Henv)
              (erm_ucids _ _ _ _ _ _ Henv) Hcal Hnu Hargs) as (r4 & S4).
  - rewrite (map_renamed_ext r1 r3 (acc_next b1) rs1);
      [ exact Hrs | | exact Hbrs ].
    exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
  - exact (all_below_mono _ _ _ (Pos.le_trans _ _ _ Hk2 Hk3) Hbrs).
  - exact Hre.
  - exact Hbe.
  - exact Hck.
  - exists r4. eapply stepped_trans; [ | exact S4 ].
    split; [ exact Hs3 | split; [ | lia ] ].
    apply (ext_trans r r1 r3 _ (acc_next b1) Hk1 He1).
    exact (ext_trans r1 r2 r3 _ _ Hk2 He2 He3).
Qed.


End Steps2.
